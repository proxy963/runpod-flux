"""Covers src/model.py: the file manifest and the build-time verifier."""

from __future__ import annotations

import fnmatch
import json
import types

import pytest

from src import model


def build_tree(root, class_name="FluxPipeline", extra_files=()):
    """A structurally complete but empty FLUX.1-dev directory."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "model_index.json").write_text(json.dumps({"_class_name": class_name}))
    for name in model.REQUIRED_DIRS:
        (root / name).mkdir(exist_ok=True)
        (root / name / "config.json").write_text("{}")
    for name in extra_files:
        (root / name).write_text("")
    return root


# --------------------------------------------------------------------------
# the file manifest
# --------------------------------------------------------------------------


def test_allow_patterns_is_the_union_of_layers():
    assert sorted(model.ALLOW_PATTERNS) == sorted(p for group in model.LAYERS.values() for p in group)


def test_layers_do_not_overlap():
    encoders, transformer = set(model.LAYERS["encoders"]), set(model.LAYERS["transformer"])
    assert not encoders & transformer


def test_every_required_component_is_covered_by_a_pattern():
    """A component missing from ALLOW_PATTERNS would not be downloaded, and
    from_pretrained would fail at cold start rather than at build time."""
    for name in model.REQUIRED_DIRS:
        probe = f"{name}/config.json"
        assert any(fnmatch.fnmatch(probe, p) for p in model.ALLOW_PATTERNS), name


def test_model_index_is_covered():
    assert any(fnmatch.fnmatch("model_index.json", p) for p in model.ALLOW_PATTERNS)


@pytest.mark.parametrize("filename", list(model.EXCLUDED))
def test_duplicate_weight_files_are_not_matched(filename):
    """flux1-dev.safetensors alone is 23.80 GB of pure duplication."""
    assert not any(fnmatch.fnmatch(filename, p) for p in model.ALLOW_PATTERNS)


def test_size_window_brackets_the_real_download():
    """33.75 GB must sit inside the floor/ceiling, with room either side."""
    actual = 33_750_000_000
    assert model.MIN_TOTAL_BYTES < actual < model.MAX_TOTAL_BYTES


# --------------------------------------------------------------------------
# verify(): the final check before the image is built
# --------------------------------------------------------------------------


def test_complete_tree_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(model, "COMPONENT_FLOORS", {})
    assert model.verify(str(build_tree(tmp_path / "good"))) == 0


def test_absent_directory_fails(tmp_path):
    assert model.verify(str(tmp_path / "nope")) == 1


def test_missing_model_index_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(model, "COMPONENT_FLOORS", {})
    root = build_tree(tmp_path / "no-index")
    (root / "model_index.json").unlink()
    assert model.verify(str(root)) == 1


def test_wrong_pipeline_class_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(model, "COMPONENT_FLOORS", {})
    root = build_tree(tmp_path / "wrong", class_name="StableDiffusionPipeline")
    assert model.verify(str(root)) == 1


@pytest.mark.parametrize("missing", model.REQUIRED_DIRS)
def test_each_missing_component_fails(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(model, "MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(model, "COMPONENT_FLOORS", {})
    root = build_tree(tmp_path / f"no-{missing}")
    (root / missing / "config.json").unlink()
    (root / missing).rmdir()
    assert model.verify(str(root)) == 1


def test_truncated_download_fails(tmp_path):
    """An empty tree is structurally valid but far under the floor."""
    assert model.verify(str(build_tree(tmp_path / "small"))) == 1


def test_hollowed_small_component_fails(tmp_path, monkeypatch):
    """The total-size floor cannot notice a lost 0.17 GB VAE next to a 23.8 GB
    transformer; the per-component floors exist for exactly that."""
    monkeypatch.setattr(model, "MIN_TOTAL_BYTES", 0)
    root = build_tree(tmp_path / "hollow")  # all components present but ~empty
    assert model.verify(str(root)) == 1


def test_duplicated_download_fails(tmp_path, monkeypatch):
    """A stray HF blob cache next to the resolved files would double the image
    to ~67 GB, which you would otherwise discover only from the push."""
    monkeypatch.setattr(model, "MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(model, "COMPONENT_FLOORS", {})
    monkeypatch.setattr(model, "MAX_TOTAL_BYTES", 1)
    assert model.verify(str(build_tree(tmp_path / "big"))) == 1


@pytest.mark.parametrize("leaked", ["flux1-dev.safetensors", "ae.safetensors"])
def test_filter_regression_is_caught(tmp_path, monkeypatch, leaked):
    monkeypatch.setattr(model, "MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(model, "COMPONENT_FLOORS", {})
    root = build_tree(tmp_path / f"leak-{leaked}", extra_files=[leaked])
    assert model.verify(str(root)) == 1


def test_directory_size_counts_nested_files(tmp_path):
    root = build_tree(tmp_path / "sized")
    (root / "transformer" / "shard.bin").write_bytes(b"x" * 1000)
    assert model.directory_size(str(root)) >= 1000


# --------------------------------------------------------------------------
# token resolution
# --------------------------------------------------------------------------


def test_token_is_read_from_any_of_the_accepted_names(monkeypatch):
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "RUNPOD_HF_TOKEN_TEMP"):
        for other in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "RUNPOD_HF_TOKEN_TEMP"):
            monkeypatch.delenv(other, raising=False)
        monkeypatch.setenv(name, f"hf_{name}")
        monkeypatch.setattr(model, "load_dotenv", lambda: None)
        assert model.get_token() == f"hf_{name}"


def test_missing_token_returns_none(monkeypatch):
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "RUNPOD_HF_TOKEN_TEMP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(model, "load_dotenv", lambda: None)
    assert model.get_token() is None


def test_download_refuses_without_a_token(monkeypatch, tmp_path):
    monkeypatch.setattr(model, "get_token", lambda: None)
    assert model.download("encoders", str(tmp_path)) == 1


def test_download_pins_the_revision(monkeypatch, tmp_path):
    """Unpinned, the Dockerfile's two download RUNs could mix revisions if
    upstream pushes between them, a corruption the size window cannot catch."""
    import huggingface_hub

    captured = {}
    monkeypatch.setattr(model, "get_token", lambda: "hf_test")
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda **kwargs: captured.update(kwargs)
    )
    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)  # manifest metadata
    assert model.download("encoders", str(tmp_path)) == 0
    assert captured["revision"] == model.REVISION
    assert len(model.REVISION) == 40  # a commit sha, not a branch name


def test_download_writes_the_manifest(monkeypatch, tmp_path):
    """The manifest is verify()'s source of exact expected sizes; it must hold
    the files the layer's patterns matched, and only those."""
    import huggingface_hub

    monkeypatch.setattr(model, "get_token", lambda: "hf_test")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: None)
    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    _FakeHfApi.sizes = [9_000_000_000, 800_000_000]  # transformer/shard-{0,1}

    assert model.download("transformer", str(tmp_path)) == 0
    manifest = json.loads((tmp_path / model.MANIFEST_NAME).read_text())
    assert manifest == {
        "transformer/shard-0.safetensors": 9_000_000_000,
        "transformer/shard-1.safetensors": 800_000_000,
    }

    # The encoders layer matches none of the fake's transformer files, and the
    # merge must not erase what the first RUN recorded.
    assert model.download("encoders", str(tmp_path)) == 0
    assert json.loads((tmp_path / model.MANIFEST_NAME).read_text()) == manifest


def test_verify_manifest_catches_a_truncated_file(tmp_path, monkeypatch):
    """The whole point: a shard short by one chunk still clears every floor, and
    only the exact-size comparison notices."""
    monkeypatch.setattr(model, "MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(model, "COMPONENT_FLOORS", {})
    root = build_tree(tmp_path / "truncated")
    (root / "transformer" / "shard.bin").write_bytes(b"x" * 1000)

    (root / model.MANIFEST_NAME).write_text(json.dumps({"transformer/shard.bin": 1000}))
    assert model.verify(str(root)) == 0

    (root / model.MANIFEST_NAME).write_text(json.dumps({"transformer/shard.bin": 2000}))
    assert model.verify(str(root)) == 1


def test_verify_manifest_catches_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "MIN_TOTAL_BYTES", 0)
    monkeypatch.setattr(model, "COMPONENT_FLOORS", {})
    root = build_tree(tmp_path / "gone")
    (root / model.MANIFEST_NAME).write_text(json.dumps({"transformer/nope.bin": 5}))
    assert model.verify(str(root)) == 1


class _FakeHfApi:
    """Stands in for HfApi in check() tests; parameterised by sibling sizes."""

    sizes: list[int] = []
    seen: dict = {}

    def __init__(self, token=None):
        pass

    def whoami(self):
        return {"name": "tester"}

    def model_info(self, repo_id, revision=None, files_metadata=False):
        type(self).seen["revision"] = revision
        siblings = [
            types.SimpleNamespace(rfilename=f"transformer/shard-{i}.safetensors", size=size)
            for i, size in enumerate(self.sizes)
        ]
        return types.SimpleNamespace(gated="auto", siblings=siblings)


def test_check_fails_when_the_audit_leaves_the_window(monkeypatch):
    """check() exists to fail BEFORE the 34 GB download; an unconditional PASS
    would wave through an upstream layout change."""
    import huggingface_hub

    monkeypatch.setattr(model, "get_token", lambda: "hf_test")
    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    _FakeHfApi.sizes = [1_000_000]  # far below the floor
    assert model.check() == 1


def test_check_passes_inside_the_window_and_audits_the_pinned_revision(monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(model, "get_token", lambda: "hf_test")
    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    _FakeHfApi.sizes = [23_800_000_000, 9_950_000_000]  # ~33.75 GB
    _FakeHfApi.seen = {}
    assert model.check() == 0
    assert _FakeHfApi.seen["revision"] == model.REVISION


def test_check_refuses_without_a_token(monkeypatch):
    """check exists to fail in two seconds rather than partway through a 34 GB
    download."""
    monkeypatch.setattr(model, "get_token", lambda: None)
    assert model.check() == 1


def test_load_dotenv_reads_the_file_without_overriding_the_environment(monkeypatch, tmp_path):
    # .env lives at the project root, beside the Dockerfile, one level above
    # src/model.py.
    env = tmp_path / ".env"
    env.write_text('HF_TOKEN=hf_from_file\nQUOTED="hf_quoted"\n# a comment\n\nBAD LINE\n')
    monkeypatch.setattr(model, "__file__", str(tmp_path / "src" / "model.py"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("QUOTED", "already-set")

    model.load_dotenv()

    import os

    assert os.environ["HF_TOKEN"] == "hf_from_file"
    assert os.environ["QUOTED"] == "already-set"  # environment wins over .env
