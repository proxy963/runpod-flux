"""The worker: text -> image with black-forest-labs/FLUX.1-dev.

Importing this module loads about 34 GB into VRAM. Module scope runs once per
worker, so that cost lands at startup instead of on the first request.
"""

from __future__ import annotations

import base64
import glob
import io
import json
import os
import sys
import time
import traceback
from typing import Any

import runpod
import torch
from diffusers import FluxPipeline
from runpod.serverless.utils import rp_validator

from .model import REVISION as MODEL_REVISION

MODEL_REPO_ID = os.environ.get("MODEL_REPO_ID", "black-forest-labs/FLUX.1-dev")
MODEL_PATH = os.environ.get("MODEL_PATH", "/models/FLUX.1-dev")
RUNPOD_CACHE_HUB = "/runpod-volume/huggingface-cache/hub"

# Baked by the Dockerfile (--build-arg BUILD_ID=...) and echoed in every response.
# Rolling releases keep stale workers serving the old image while the console
# already shows the new one, so a release is only proven from the data path.
BUILD_ID = os.environ.get("BUILD_ID", "dev")

# resident keeps everything on the GPU; the offload modes trade speed for VRAM on
# smaller cards. An unknown value stops the worker here. If it fell through to
# resident, a smaller card would OOM at request time instead of at startup.
MEMORY_MODES = {"resident", "model_offload", "sequential_offload"}
MEMORY_MODE = os.environ.get("MEMORY_MODE", "resident")
if MEMORY_MODE not in MEMORY_MODES:
    raise RuntimeError(f"MEMORY_MODE must be one of {sorted(MEMORY_MODES)}; got {MEMORY_MODE!r}.")

# Parsed here for the same reason: a typo in the endpoint env should stop the worker
# at startup rather than crash main() after the model has spent 7 s loading.
try:
    WORKER_CONCURRENCY = int(os.environ.get("WORKER_CONCURRENCY", "1"))
except ValueError:
    raise RuntimeError(
        f"WORKER_CONCURRENCY must be an integer; got {os.environ.get('WORKER_CONCURRENCY')!r}."
    ) from None

MAX_STEPS = 50
MIN_DIMENSION = 256
MAX_DIMENSION = 1536
DIMENSION_MULTIPLE = 16  # the VAE downsamples by 8 and the transformer packs latents 2x2
MAX_IMAGES = 4
MAX_SEQUENCE_LENGTH = 512  # T5's window on FLUX.1-dev


MAX_PAYLOAD_BYTES = 19 * 1024 * 1024

# Types, defaults, and unknown-key rejection only. rp_validator skips its own
# `constraints` check whenever a value's type matches the default's
# (rp_validator.py:72 in runpod 1.11.0), so range checks live in _check_bounds.
INPUT_SCHEMA: dict[str, Any] = {
    "prompt": {"type": str, "required": True},
    "num_inference_steps": {"type": int, "required": False, "default": 28},
    "guidance_scale": {"type": float, "required": False, "default": 3.5},
    "width": {"type": int, "required": False, "default": 1024},
    "height": {"type": int, "required": False, "default": 1024},
    "seed": {"type": int, "required": False, "default": None},
    "num_images": {"type": int, "required": False, "default": 1},
    "output_format": {"type": str, "required": False, "default": "png"},
}

# There is no negative_prompt field. The pinned pipeline does accept one, but it
# is inert unless true_cfg_scale > 1 (do_true_cfg gate), and true CFG runs the
# transformer twice per step (~2x cost). Rejecting beats accepting a field that
# defaults to a silent no-op; exposing it is a deliberate, priced schema change.

BOUNDS: dict[str, tuple[float, float]] = {
    "num_inference_steps": (1, MAX_STEPS),
    "guidance_scale": (0.0, 20.0),
    "width": (MIN_DIMENSION, MAX_DIMENSION),
    "height": (MIN_DIMENSION, MAX_DIMENSION),
    "num_images": (1, MAX_IMAGES),
    "seed": (0, 2**32 - 1),
}

CHOICES = {"output_format": {"png", "jpeg"}}


def _check_bounds(
    params: dict[str, Any], requested_dims: dict[str, int] | None = None
) -> list[str]:
    """Range and enum checks. Values outside the bounds produce an error instead
    of being clamped."""
    errors = []

    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        errors.append("prompt must be a non-empty string.")
    elif len(prompt) > 4000:
        errors.append(f"prompt is {len(prompt)} characters; the limit is 4000.")

    for key, (low, high) in BOUNDS.items():
        value = params.get(key)
        if value is None:  # seed is optional
            continue
        # bool is a subclass of int in Python, so `true` would otherwise pass as 1.
        if isinstance(value, bool):
            errors.append(f"{key} must be a number; got a boolean ({str(value).lower()}).")
            continue
        if not low <= value <= high:
            if requested_dims and key in requested_dims:
                # Report the value the caller sent rather than the snapped one.
                errors.append(
                    f"{key} must be between {low} and {high}; "
                    f"got {requested_dims[key]} (snaps to {value})."
                )
            else:
                errors.append(f"{key} must be between {low} and {high}; got {value}.")

    for key, allowed in CHOICES.items():
        if params.get(key) not in allowed:
            errors.append(f"{key} must be one of {sorted(allowed)}; got {params.get(key)!r}.")

    return errors


def _resolve_model() -> tuple[str, str]:
    """Return (source, strategy): baked into the image, staged by Runpod's model
    cache, or downloaded from the Hub at cold start as a last resort."""
    if os.path.isfile(os.path.join(MODEL_PATH, "model_index.json")):
        return MODEL_PATH, "baked"

    # Prefer the snapshot matching the pinned revision (cache snapshot dirs are
    # named by commit hash); otherwise take the newest and say so — the other two
    # strategies enforce the pin, and this one silently loading a different
    # revision would break the reproducibility contract without a trace. Every
    # candidate must carry transformer/: a partially staged snapshot can hold
    # model_index.json alone and would fail later inside from_pretrained.
    folder = "models--" + MODEL_REPO_ID.replace("/", "--")
    snapshots = sorted(
        glob.glob(os.path.join(RUNPOD_CACHE_HUB, folder, "snapshots", "*")),
        key=os.path.getmtime,
        reverse=True,
    )
    pinned = [p for p in snapshots if os.path.basename(p).startswith(MODEL_REVISION)]
    for path in pinned + [p for p in snapshots if p not in pinned]:
        if os.path.isfile(os.path.join(path, "model_index.json")) and os.path.isdir(
            os.path.join(path, "transformer")
        ):
            if path not in pinned:
                print(
                    f"WARNING: runpod cache snapshot {os.path.basename(path)[:12]} does not "
                    f"match the pinned revision {MODEL_REVISION[:12]}; loading it anyway."
                )
            return path, "runpod_cache"

    warning = (
        f"WARNING: no local weights at {MODEL_PATH!r} or {RUNPOD_CACHE_HUB!r}. "
        f"Falling back to downloading {MODEL_REPO_ID!r} at cold start, on billed GPU time."
    )
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        warning += (
            " HF_HUB_OFFLINE=1 is set, so this download will fail immediately: the image "
            "was built without weights and cannot serve. Deploy an image that has them."
        )
    else:
        warning += (
            f" {MODEL_REPO_ID!r} is a gated repo, so the endpoint also needs HF_TOKEN set, "
            "or the download fails with 401."
        )
    print(warning)
    return MODEL_REPO_ID, "hub_download"


# Nothing at module scope is caught: a startup failure should crash the worker,
# which shows up in the worker logs as a restart loop, rather than leave it
# serving with a broken model.
if not torch.cuda.is_available():
    raise RuntimeError(
        "No CUDA device available. This worker needs a GPU with about 37 GB of VRAM; "
        "check the endpoint's GPU configuration."
    )

MODEL_SOURCE, STRATEGY = _resolve_model()
print(f"[startup] loading {MODEL_SOURCE!r} (strategy={STRATEGY})")

_started = time.perf_counter()
# A .bin checkpoint is a pickle and can execute code at load time. FLUX.1-dev ships
# safetensors only; use_safetensors pins the loader in case MODEL_REPO_ID is ever
# pointed at another repo.
_load_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "use_safetensors": True}
if STRATEGY == "hub_download":
    # The runtime fallback downloads the same pinned revision the image was built
    # from, not whatever the upstream default branch points at today.
    _load_kwargs["revision"] = MODEL_REVISION
PIPELINE = FluxPipeline.from_pretrained(MODEL_SOURCE, **_load_kwargs)

if MEMORY_MODE == "sequential_offload":
    PIPELINE.enable_sequential_cpu_offload()
elif MEMORY_MODE == "model_offload":
    PIPELINE.enable_model_cpu_offload()
else:
    PIPELINE.to("cuda")

# Decode latents one image at a time. The output is identical, and it avoids the
# batched-decode VRAM spike: 4 images at 1536x1536 used to OOM inside the VAE after
# all the denoising had already run.
PIPELINE.vae.enable_slicing()

# diffusers prints a per-step progress bar, which is about 50 log lines per request.
PIPELINE.set_progress_bar_config(disable=True)

MODEL_LOAD_S = round(time.perf_counter() - _started, 2)
GPU_NAME = torch.cuda.get_device_name(0)
print(f"[startup] ready in {MODEL_LOAD_S}s on {GPU_NAME} ({MEMORY_MODE}, build={BUILD_ID})")


def _snap(value: int) -> int:
    """Round to the nearest DIMENSION_MULTIPLE, with a floor of one multiple.

    The floor matters because round() is banker's rounding: round(8/16)*16 is 0.
    This never clamps into range; a value that snaps outside the bounds still
    reaches _check_bounds and is rejected there.
    """
    return max(DIMENSION_MULTIPLE, round(value / DIMENSION_MULTIPLE) * DIMENSION_MULTIPLE)


def _invalid(reasons: list[str]) -> dict[str, Any]:
    # The platform surfaces `error` separately from the rest of the output, so the
    # message has to stand on its own. `details` carries the same list, structured.
    return {"error": "invalid input: " + " ".join(reasons), "details": reasons}


def _encode(image, output_format: str) -> str:
    buffer = io.BytesIO()
    if output_format == "jpeg":
        image.convert("RGB").save(buffer, format="JPEG", quality=95)
    else:
        image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _cuda_context_ok() -> bool:
    """Probe the CUDA context with one trivial op. A device assert or illegal
    memory access poisons the context for the whole process, after which every
    kernel launch raises — but the exception that *caused* it does not always
    say so: CUBLAS_STATUS_EXECUTION_FAILED carries no 'cuda' substring at all,
    which is why this probe exists instead of pattern-matching exception text."""
    try:
        torch.zeros(4, device="cuda").sum().item()
        return True
    except Exception:  # noqa: BLE001
        return False


def handler(job: dict[str, Any]) -> dict[str, Any]:
    # An exception escaping this function makes the SDK send the caller the full
    # traceback plus the worker hostname and id, so caller-controlled input must
    # never raise. rp_validator itself can raise on valid JSON in runpod 1.11.0:
    # non-dict input crashes it (TypeError while indexing, verified against the
    # installed SDK), and a huge number in the float-typed guidance_scale raises
    # OverflowError inside the int-to-float coercion.
    job_id = job.get("id", "unknown")
    raw = job.get("input")
    if not isinstance(raw, dict):
        return _invalid([f"input must be a JSON object; got {type(raw).__name__}."])
    try:
        validated = rp_validator.validate(raw, INPUT_SCHEMA)
    except Exception:  # noqa: BLE001
        print(f"[handler] job={job_id} validator crashed\n{traceback.format_exc()}")
        return _invalid(["input could not be validated; check field types and magnitudes."])
    if "errors" in validated:
        return _invalid(validated["errors"])
    params = validated["validated_input"]

    # Snap first, so near misses normalize instead of being rejected. The range gate
    # also prevents a crash: JSON integers are unbounded, and _snap's float division
    # raises OverflowError past about 1.8e308.
    adjustments = []
    requested_dims: dict[str, int] = {}
    for axis in ("width", "height"):
        requested = params[axis]
        if (
            not isinstance(requested, int)
            or isinstance(requested, bool)
            or not 0 <= requested <= 2 * MAX_DIMENSION
        ):
            continue
        snapped = _snap(requested)
        if snapped != requested:
            adjustments.append(f"{axis} {requested} -> {snapped}")
            requested_dims[axis] = requested
            params[axis] = snapped

    errors = _check_bounds(params, requested_dims)
    if errors:
        return _invalid(errors)

    # The parameters block must echo what generation actually used.
    prompt = params["prompt"] = params["prompt"].strip()
    seed = params["seed"]
    if seed is None:
        # Draw one and echo it back, so any image can be reproduced later.
        seed = params["seed"] = int.from_bytes(os.urandom(4), "big")
    generator = torch.Generator("cuda").manual_seed(seed)

    started = time.perf_counter()
    try:
        images = PIPELINE(
            prompt=prompt,
            num_inference_steps=params["num_inference_steps"],
            guidance_scale=params["guidance_scale"],
            width=params["width"],
            height=params["height"],
            num_images_per_prompt=params["num_images"],
            max_sequence_length=MAX_SEQUENCE_LENGTH,
            generator=generator,
        ).images
    except torch.OutOfMemoryError as exc:
        # OOM does not poison the context, so the worker survives — but hand the
        # allocator its memory back: a fragmented cache after OOM can fail the
        # next allocation the card actually has room for.
        torch.cuda.empty_cache()
        return {
            "error": (
                f"out of GPU memory: {exc}. FLUX.1-dev needs about 37 GB resident at "
                "1024x1024. Use a 48 GB GPU, or set MEMORY_MODE=model_offload to trade "
                "latency for VRAM."
            )
        }
    except Exception as exc:  # noqa: BLE001
        # The traceback stays in the worker logs. Callers get the exception type
        # only, because CUDA and driver errors arrive as bare RuntimeErrors whose
        # messages can contain host paths.
        print(f"[handler] job={job_id} generation failed\n{traceback.format_exc()}")
        response: dict[str, Any] = {
            "error": f"generation failed: {type(exc).__name__}. See worker logs for detail."
        }
        # A poisoned CUDA context fails every later job on this worker while
        # billing for each. refresh_worker asks the platform to replace the
        # worker after this response is delivered. The text match catches the
        # classic messages cheaply; the probe catches the ones it cannot.
        text = f"{type(exc).__name__} {exc}".lower()
        if (
            "cuda" in text
            or "device-side" in text
            or "illegal memory" in text
            or not _cuda_context_ok()
        ):
            response["refresh_worker"] = True
        return response
    inference_s = time.perf_counter() - started

    try:
        encoded = [_encode(image, params["output_format"]) for image in images]
        payload_bytes = sum(len(item) for item in encoded)

        # The GPU time is already spent by the time the size is known, so an
        # oversized PNG result is re-encoded as JPEG instead of thrown away. The
        # switch is reported in adjustments.
        if payload_bytes > MAX_PAYLOAD_BYTES and params["output_format"] == "png":
            encoded = [_encode(image, "jpeg") for image in images]
            adjustments.append(
                f"output_format png -> jpeg ({payload_bytes / 1048576:.1f} MiB would "
                f"exceed the {MAX_PAYLOAD_BYTES // 1048576} MiB result limit and be "
                "discarded undelivered)"
            )
            params["output_format"] = "jpeg"
            payload_bytes = sum(len(item) for item in encoded)
    except Exception as exc:  # noqa: BLE001
        # Same rule as generation: nothing caller-facing may carry a traceback.
        print(f"[handler] job={job_id} encoding failed\n{traceback.format_exc()}")
        return {"error": f"encoding failed: {type(exc).__name__}. See worker logs for detail."}

    if payload_bytes > MAX_PAYLOAD_BYTES:
        return {
            "error": (
                f"result is {payload_bytes / 1048576:.1f} MiB, over the "
                f"{MAX_PAYLOAD_BYTES // 1048576} MiB limit even as JPEG. Request fewer "
                "images or a smaller size; a larger result would be discarded by the "
                "platform and still billed."
            )
        }

    print(
        f"[handler] job={job_id} {len(images)} image(s) at "
        f"{params['width']}x{params['height']}, {params['num_inference_steps']} steps, "
        f"{inference_s:.2f}s, {payload_bytes / 1048576:.1f} MiB"
    )

    response = {
        "images": encoded,
        "parameters": params,
        "timings": {
            "inference_s": round(inference_s, 3),
            "seconds_per_image": round(inference_s / len(images), 3),
            "model_load_s": MODEL_LOAD_S,
        },
        "payload_base64_bytes": payload_bytes,
        "worker": {
            "strategy": STRATEGY,
            "gpu": GPU_NAME,
            "memory_mode": MEMORY_MODE,
            "build": BUILD_ID,
        },
    }
    if adjustments:
        response["adjustments"] = adjustments
    return response


def selftest() -> int:
    """Run one generation locally, without the serverless wrapper.

    Usage: python handler.py --test   (needs a 48 GB GPU and the weights)
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "test_input.json"), encoding="utf-8") as fh:
        job = json.load(fh)
    job.setdefault("id", "selftest")
    result = handler(job)
    if "error" in result:
        print(f"FAILED: {result['error']}")
        return 1

    os.makedirs("outputs", exist_ok=True)
    for index, encoded in enumerate(result["images"]):
        path = os.path.join("outputs", f"selftest-{index}.png")
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(encoded))
        print(f"saved {path}")
    print(f"timings: {result['timings']}")
    print(f"worker:  {result['worker']}")
    return 0


def main() -> None:
    """Serve requests; --test runs one local generation instead."""
    if "--test" in sys.argv:
        raise SystemExit(selftest())

    # concurrency_modifier lets one worker claim several jobs at once. A sync handler
    # still runs them one at a time (the SDK calls it on the event loop), so it buys
    # no parallelism. In testing it helped only when max workers was 1, saving about
    # 1.6 s of dispatch per job, and made bursts about 50% slower once spare workers
    # existed, because claimed jobs hide queue depth from the autoscaler, so it is left at 1 here.
    config: dict[str, Any] = {"handler": handler}
    if WORKER_CONCURRENCY > 1:
        config["concurrency_modifier"] = lambda _current: WORKER_CONCURRENCY
    runpod.serverless.start(config)
