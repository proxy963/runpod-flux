"""Test scaffolding.

`src/app.py` builds the pipeline at import and refuses to start without CUDA, so
importing it in a test would either need a GPU or download 33.75 GB. Both `torch`
and `diffusers` are therefore stubbed before the import, which keeps the whole
suite runnable without a GPU, network access, or the weights.

Real-model behaviour cannot be tested here; test_endpoint.py covers it against
the deployed endpoint.
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

import pytest
from PIL import Image

STUB_GPU = "STUB GPU"


class FakeGenerator:
    def __init__(self, device):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


class FakeResult:
    def __init__(self, images):
        self.images = images


# What from_pretrained was handed at import time. Kept outside FakePipeline so
# a per-test reset() cannot erase it.
LOAD_CALL: dict = {}


class FakeVae:
    def __init__(self):
        self.sliced = False

    def enable_slicing(self):
        self.sliced = True


class FakePipeline:
    """Records what it was called with; can be told to fail.

    `vae` and `progress_bar_disabled` are set once at import time by handler.py
    and survive reset(), which only clears per-test state.
    """

    def __init__(self):
        self.vae = FakeVae()
        self.progress_bar_disabled = None
        self.reset()

    def reset(self):
        self.calls = []
        self.placement = None
        self.raise_oom = False
        self.raise_other = False
        self.raise_exc = None

    def to(self, device):
        self.placement = f"to:{device}"
        return self

    def enable_model_cpu_offload(self):
        self.placement = "model_offload"

    def enable_sequential_cpu_offload(self):
        self.placement = "sequential_offload"

    def set_progress_bar_config(self, **kwargs):
        self.progress_bar_disabled = kwargs.get("disable")

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.raise_oom:
            raise sys.modules["torch"].OutOfMemoryError("CUDA out of memory. Tried to allocate 40.00 GiB")
        if self.raise_other:
            raise RuntimeError("something else broke")
        if self.raise_exc is not None:
            raise self.raise_exc
        count = kwargs.get("num_images_per_prompt", 1)
        size = (kwargs["width"], kwargs["height"])
        return FakeResult([Image.new("RGB", size, (10, 20, 30)) for _ in range(count)])


PIPELINE = FakePipeline()

# Grows by one whenever the worker calls torch.cuda.empty_cache().
EMPTY_CACHE_CALLS: list = []


def _install_stubs(cuda_available: bool = True) -> None:
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bfloat16"
    torch.Generator = FakeGenerator

    class OutOfMemoryError(RuntimeError):
        pass

    torch.OutOfMemoryError = OutOfMemoryError

    class _FakeTensor:
        def sum(self):
            return self

        def item(self):
            return 0.0

    torch.zeros = lambda *args, **kwargs: _FakeTensor()  # the CUDA context probe
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda index: STUB_GPU,
        empty_cache=lambda: EMPTY_CACHE_CALLS.append(1),
    )
    sys.modules["torch"] = torch

    diffusers = types.ModuleType("diffusers")

    class _FluxPipeline:
        @staticmethod
        def from_pretrained(source, **kwargs):
            PIPELINE.reset()
            LOAD_CALL.clear()
            LOAD_CALL.update(source=source, **kwargs)
            return PIPELINE

    diffusers.FluxPipeline = _FluxPipeline
    sys.modules["diffusers"] = diffusers


def _baked_model_dir() -> Path:
    """A directory that _resolve_model() will classify as `baked`. Created in the
    system temp dir so the suite leaves nothing behind in the repo."""
    path = Path(tempfile.mkdtemp(prefix="flux-fake-model-"))
    (path / "model_index.json").write_text(json.dumps({"_class_name": "FluxPipeline"}))
    return path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pytest_configure():
    import os

    os.environ["MODEL_PATH"] = str(_baked_model_dir())
    _install_stubs()


WORKER_MODULE = "src.app"


@pytest.fixture
def worker():
    """The imported worker module, with a clean fake pipeline."""
    import importlib

    module = importlib.import_module(WORKER_MODULE)
    PIPELINE.reset()
    return module


@pytest.fixture
def pipeline():
    PIPELINE.reset()
    return PIPELINE


@pytest.fixture
def run(worker):
    """Call the handler with an input payload."""

    def _run(payload):
        return worker.handler({"id": "test", "input": payload})

    return _run
