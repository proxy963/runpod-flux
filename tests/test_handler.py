"""Edge coverage for handler.py: validation, bounds, snapping, output, failures."""

from __future__ import annotations

import base64
import importlib
import io
import sys

import pytest
from PIL import Image

from conftest import STUB_GPU, WORKER_MODULE

VALID = {"prompt": "a red fox"}


def decode(result, index=0):
    return Image.open(io.BytesIO(base64.b64decode(result["images"][index])))


def rejected(result) -> bool:
    """A rejection must carry its reason in `error` itself: Runpod splits that
    key from the rest of the output and its local server drops the remainder."""
    error = result.get("error", "")
    return error.startswith("invalid input:") and len(error) > len("invalid input: ")


# --------------------------------------------------------------------------
# startup
# --------------------------------------------------------------------------


def test_pipeline_built_once_at_import(worker):
    assert worker.PIPELINE is not None
    assert worker.MODEL_LOAD_S >= 0
    assert worker.GPU_NAME == STUB_GPU


def test_baked_weights_are_detected(worker):
    assert worker.STRATEGY == "baked"


def test_loads_in_bfloat16_from_the_resolved_source(worker):
    """FLUX.1-dev is published in bf16; loading fp32 would double the VRAM."""
    from conftest import LOAD_CALL

    assert LOAD_CALL["source"] == worker.MODEL_PATH
    assert LOAD_CALL["torch_dtype"] == "bfloat16"


def test_pickle_checkpoints_are_refused(worker):
    """.bin checkpoints are pickles, i.e. arbitrary code execution at load."""
    from conftest import LOAD_CALL

    assert LOAD_CALL["use_safetensors"] is True


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("resident", "to:cuda"),
        ("model_offload", "model_offload"),
        ("sequential_offload", "sequential_offload"),
    ],
)
def test_memory_mode_selects_the_placement(monkeypatch, mode, expected):
    """The same image runs on 48 GB resident or a smaller card with offload."""
    import conftest

    try:
        monkeypatch.setenv("MEMORY_MODE", mode)
        _reimport_handler()
        assert conftest.PIPELINE.placement == expected
    finally:
        monkeypatch.delenv("MEMORY_MODE", raising=False)
        _reimport_handler()


def test_unknown_memory_mode_refuses_to_start(monkeypatch):
    """A typo (model-offload with a hyphen) silently meaning `resident` would
    surface as request-time OOMs on a 24 GB card instead of a startup error."""
    try:
        monkeypatch.setenv("MEMORY_MODE", "model-offload")
        sys.modules.pop(WORKER_MODULE, None)
        with pytest.raises(RuntimeError, match="MEMORY_MODE"):
            importlib.import_module(WORKER_MODULE)
    finally:
        monkeypatch.delenv("MEMORY_MODE", raising=False)
        _reimport_handler()


def test_vae_slicing_and_progress_bar_configured_at_startup(worker):
    """Slicing removes the batched VAE-decode VRAM spike (OOM *after* paying
    for all the denoising steps); the tqdm bar would be ~50 log lines/request."""
    from conftest import PIPELINE

    assert PIPELINE.vae.sliced is True
    assert PIPELINE.progress_bar_disabled is True


def _reimport_handler():
    sys.modules.pop(WORKER_MODULE, None)
    return importlib.import_module(WORKER_MODULE)


def test_missing_cuda_refuses_to_start():
    """A CPU fallback would take minutes per image."""
    import conftest

    try:
        conftest._install_stubs(cuda_available=False)
        sys.modules.pop(WORKER_MODULE, None)
        with pytest.raises(RuntimeError, match="No CUDA device"):
            importlib.import_module(WORKER_MODULE)
    finally:
        # try/finally so one failed assert cannot leave a broken module in
        # sys.modules and cascade into every later test.
        conftest._install_stubs(cuda_available=True)
        _reimport_handler()


def _snapshot(base, name, complete=True):
    path = base / name
    path.mkdir(parents=True)
    (path / "model_index.json").write_text("{}")
    if complete:
        (path / "transformer").mkdir()
    return path


def test_resolution_order_prefers_baked_then_cache_then_hub(worker, tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "MODEL_PATH", str(tmp_path / "nothing"))
    monkeypatch.setattr(worker, "RUNPOD_CACHE_HUB", str(tmp_path / "also-nothing"))
    source, strategy = worker._resolve_model()
    assert (source, strategy) == (worker.MODEL_REPO_ID, "hub_download")

    snapshots = tmp_path / "cache" / "models--black-forest-labs--FLUX.1-dev" / "snapshots"
    _snapshot(snapshots, "abc")
    monkeypatch.setattr(worker, "RUNPOD_CACHE_HUB", str(tmp_path / "cache"))
    assert worker._resolve_model()[1] == "runpod_cache"


def test_cache_resolution_prefers_newest_complete_snapshot(worker, tmp_path, monkeypatch):
    """Hash order is arbitrary; a partially staged snapshot (index present,
    transformer absent) must lose to an older complete one."""
    import os

    monkeypatch.setattr(worker, "MODEL_PATH", str(tmp_path / "nothing"))
    snapshots = tmp_path / "cache" / "models--black-forest-labs--FLUX.1-dev" / "snapshots"
    old_complete = _snapshot(snapshots, "aaa-old-complete")
    new_partial = _snapshot(snapshots, "zzz-new-partial", complete=False)
    os.utime(old_complete, (1_000_000, 1_000_000))
    os.utime(new_partial, (2_000_000, 2_000_000))
    monkeypatch.setattr(worker, "RUNPOD_CACHE_HUB", str(tmp_path / "cache"))

    source, strategy = worker._resolve_model()
    assert (source, strategy) == (str(old_complete), "runpod_cache")

    # ...and between two complete snapshots, the newest wins.
    newest = _snapshot(snapshots, "bbb-newest-complete")
    os.utime(newest, (3_000_000, 3_000_000))
    assert worker._resolve_model()[0] == str(newest)


# --------------------------------------------------------------------------
# happy path and response shape
# --------------------------------------------------------------------------


def test_defaults_are_applied(run):
    result = run(VALID)
    params = result["parameters"]
    assert params["num_inference_steps"] == 28
    assert params["guidance_scale"] == 3.5
    assert (params["width"], params["height"]) == (1024, 1024)
    assert params["num_images"] == 1
    # no seed given: the handler draws one and echoes it (tested in detail below)
    assert isinstance(params["seed"], int)
    assert params["output_format"] == "png"


def test_response_shape(run):
    result = run(VALID)
    assert set(result) >= {"images", "parameters", "timings", "payload_base64_bytes", "worker"}
    assert isinstance(result["images"], list) and len(result["images"]) == 1
    assert result["timings"]["inference_s"] >= 0
    assert result["timings"]["model_load_s"] >= 0
    assert result["payload_base64_bytes"] == len(result["images"][0])
    assert result["worker"] == {
        "strategy": "baked",
        "gpu": STUB_GPU,
        "memory_mode": "resident",
        "build": "dev",
    }


def test_payload_is_not_duplicated_under_a_second_key(run):
    """A 1024x1024 PNG is about a megabyte of base64. Shipping it twice would
    halve how many images fit under the response size limit."""
    assert "image" not in run(VALID)


def test_image_is_a_real_decodable_png(run):
    image = decode(run(VALID))
    assert image.format == "PNG"
    assert image.size == (1024, 1024)


def test_prompt_is_stripped(run, pipeline):
    result = run({"prompt": "  a red fox  "})
    assert result["parameters"]["prompt"] == "a red fox"
    assert pipeline.calls[0]["prompt"] == "a red fox"


def test_no_adjustments_key_when_nothing_was_adjusted(run):
    assert "adjustments" not in run(VALID)


# --------------------------------------------------------------------------
# what reaches the pipeline
# --------------------------------------------------------------------------


def test_pipeline_receives_the_validated_parameters(run, pipeline):
    run({"prompt": "x", "num_inference_steps": 4, "guidance_scale": 2.0, "width": 512, "height": 768})
    call = pipeline.calls[0]
    assert call["num_inference_steps"] == 4
    assert call["guidance_scale"] == 2.0
    assert (call["width"], call["height"]) == (512, 768)


def test_t5_sequence_length_is_pinned(run, pipeline):
    """FLUX.1-dev's T5 window is 512; leaving it unset silently truncates."""
    run(VALID)
    assert pipeline.calls[0]["max_sequence_length"] == 512


def test_seed_produces_a_seeded_generator(run, pipeline):
    run({"prompt": "x", "seed": 42})
    generator = pipeline.calls[0]["generator"]
    assert generator.seed == 42
    assert generator.device == "cuda"


def test_no_seed_draws_one_and_echoes_it(run, pipeline):
    """Without a seed the handler picks one and returns it in parameters, so any
    image can still be reproduced later."""
    result = run(VALID)
    seed = result["parameters"]["seed"]
    assert isinstance(seed, int) and not isinstance(seed, bool)
    assert 0 <= seed <= 2**32 - 1
    assert pipeline.calls[0]["generator"].seed == seed


def test_seed_zero_is_honoured_not_treated_as_absent(run, pipeline):
    run({"prompt": "x", "seed": 0})
    assert pipeline.calls[0]["generator"].seed == 0


# --------------------------------------------------------------------------
# rejection: every bound, both ends
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({}, id="missing prompt"),
        pytest.param({"prompt": "   "}, id="whitespace prompt"),
        pytest.param({"prompt": ""}, id="empty prompt"),
        pytest.param({"prompt": "x" * 4001}, id="prompt too long"),
        pytest.param({"prompt": "x", "num_inference_steps": 0}, id="steps below min"),
        pytest.param({"prompt": "x", "num_inference_steps": 51}, id="steps above max"),
        pytest.param({"prompt": "x", "guidance_scale": -0.1}, id="guidance below min"),
        pytest.param({"prompt": "x", "guidance_scale": 20.1}, id="guidance above max"),
        pytest.param({"prompt": "x", "width": 8}, id="width below min"),
        pytest.param({"prompt": "x", "width": 4096}, id="width above max"),
        pytest.param({"prompt": "x", "height": 8}, id="height below min"),
        pytest.param({"prompt": "x", "height": 4096}, id="height above max"),
        pytest.param({"prompt": "x", "num_images": 0}, id="num_images below min"),
        pytest.param({"prompt": "x", "num_images": 5}, id="num_images above max"),
        pytest.param({"prompt": "x", "seed": -1}, id="negative seed"),
        pytest.param({"prompt": "x", "seed": 2**32}, id="seed above range"),
        pytest.param({"prompt": "x", "output_format": "bmp"}, id="bad output_format"),
        pytest.param({"prompt": "x", "negative_prompt": "blurry"}, id="negative_prompt rejected"),
        pytest.param({"prompt": "x", "return_type": "s3_url"}, id="removed return_type rejected"),
        pytest.param({"prompt": "x", "step": 4}, id="typo'd key"),
        pytest.param({"prompt": 42}, id="prompt wrong type"),
        pytest.param({"prompt": "x", "width": "1024"}, id="width wrong type"),
    ],
)
def test_invalid_input_is_rejected_with_a_reason(run, payload):
    assert rejected(run(payload))


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"prompt": "x", "num_inference_steps": 1}, id="steps at min"),
        pytest.param({"prompt": "x", "num_inference_steps": 50}, id="steps at max"),
        pytest.param({"prompt": "x", "guidance_scale": 0.0}, id="guidance at min"),
        pytest.param({"prompt": "x", "guidance_scale": 20.0}, id="guidance at max"),
        pytest.param({"prompt": "x", "width": 256, "height": 256}, id="dimensions at min"),
        pytest.param({"prompt": "x", "width": 1536, "height": 1536}, id="dimensions at max"),
        pytest.param({"prompt": "x", "seed": 0}, id="seed at min"),
        pytest.param({"prompt": "x", "seed": 2**32 - 1}, id="seed at max"),
        pytest.param({"prompt": "x", "num_images": 4}, id="num_images at max"),
        pytest.param({"prompt": "x" * 4000}, id="prompt at max length"),
    ],
)
def test_boundary_values_are_accepted(run, payload):
    assert "error" not in run(payload)


def test_rejection_names_the_offending_field(run):
    error = run({"prompt": "x", "num_inference_steps": 10000})["error"]
    assert "num_inference_steps" in error and "10000" in error


def test_multiple_problems_are_all_reported(run):
    result = run({"prompt": "", "width": 9000, "num_images": 50})
    assert len(result["details"]) == 3
    for field in ("prompt", "width", "num_images"):
        assert field in result["error"]


def test_guidance_scale_accepts_an_int(run, pipeline):
    """rp_validator coerces int -> float for float-typed fields."""
    assert "error" not in run({"prompt": "x", "guidance_scale": 4})
    assert pipeline.calls[0]["guidance_scale"] == 4.0


def test_bounds_survive_the_sdk_validator_bug(worker):
    """runpod 1.11.0's rp_validator skips `constraints` whenever a supplied value
    matches the type of its default (the early `continue` at rp_validator.py:72),
    so ranges are enforced in _check_bounds. Proven against the installed SDK
    here, not just asserted in a docstring."""
    from runpod.serverless.utils import rp_validator

    # Direct proof with a constraints-bearing schema: a value of the default's
    # type sails past its own constraint...
    probe = {"n": {"type": int, "required": False, "default": 5,
                   "constraints": lambda n: 1 <= n <= 50}}
    assert "errors" not in rp_validator.validate({"n": 10000}, probe)
    # ...while a type mismatch reaches that same constraint and fails it,
    # proving the check exists and the skip is what bypasses it.
    assert "errors" in rp_validator.validate({"n": 10000.0}, probe)

    validated = rp_validator.validate({"prompt": "x", "num_inference_steps": 10000}, worker.INPUT_SCHEMA)
    assert "errors" not in validated  # our schema: the SDK lets 10000 through...
    assert worker._check_bounds(validated["validated_input"])  # ...and we catch it


# --------------------------------------------------------------------------
# dimension snapping
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "requested,expected",
    [(1024, 1024), (250, 256), (260, 256), (300, 304), (1530, 1536), (257, 256)],
)
def test_snap_rounds_to_a_legal_multiple(worker, requested, expected):
    assert worker._snap(requested) == expected


def test_snap_floors_at_one_multiple(worker):
    """round(8/16) is round(0.5), and Python rounds half to even -> 0."""
    assert worker._snap(8) == 16
    assert worker._snap(1) == 16


def test_snap_never_clamps_down(worker):
    """Clamping would turn an absurd 4096 into a valid 1536 instead of letting
    the bounds check reject it."""
    assert worker._snap(4096) == 4096


def test_snapping_is_applied_and_reported(run):
    result = run({"prompt": "x", "width": 250, "height": 300})
    assert (result["parameters"]["width"], result["parameters"]["height"]) == (256, 304)
    assert len(result["adjustments"]) == 2
    assert decode(result).size == (256, 304)


def test_snapping_does_not_rescue_out_of_range_dimensions(run):
    assert rejected(run({"prompt": "x", "width": 8}))
    assert rejected(run({"prompt": "x", "width": 4096}))


@pytest.mark.parametrize("axis", ["width", "height"])
def test_arbitrary_precision_integers_are_rejected_not_crashed(run, axis):
    """JSON integers are unbounded, and _snap divides by a float. A 400-digit
    value used to raise OverflowError, and an unhandled exception here is not
    just a crash: the SDK hands the caller a traceback plus the worker hostname
    and id."""
    huge = int("9" * 400)
    result = run({"prompt": "x", axis: huge})
    assert rejected(result)
    assert "traceback" not in str(result).lower()


@pytest.mark.parametrize("value", [-1, 0, 2**63, 10**18])
def test_extreme_dimensions_are_rejected_cleanly(run, value):
    assert rejected(run({"prompt": "x", "width": value}))


# --------------------------------------------------------------------------
# output formats and batching
# --------------------------------------------------------------------------


def test_jpeg_output(run):
    assert decode(run({"prompt": "x", "output_format": "jpeg"})).format == "JPEG"


def test_multiple_images(run, pipeline):
    result = run({"prompt": "x", "num_images": 3})
    assert len(result["images"]) == 3
    assert pipeline.calls[0]["num_images_per_prompt"] == 3
    assert result["payload_base64_bytes"] == sum(len(i) for i in result["images"])


def test_seconds_per_image_divides_by_the_batch(run):
    result = run({"prompt": "x", "num_images": 2})
    timings = result["timings"]
    assert timings["seconds_per_image"] == pytest.approx(timings["inference_s"] / 2, abs=0.01)


# --------------------------------------------------------------------------
# failure paths
# --------------------------------------------------------------------------


def test_out_of_memory_returns_a_structured_error(run, pipeline):
    pipeline.raise_oom = True
    result = run(VALID)
    assert "out of GPU memory" in result["error"]
    assert "MEMORY_MODE=model_offload" in result["error"]
    assert "images" not in result


def test_unexpected_generation_errors_return_a_generic_error(run, pipeline):
    """An exception escaping the handler makes the SDK send the caller the full
    traceback plus the worker's hostname and id. So unexpected failures return
    the exception *type* only; the traceback goes to the worker logs."""
    pipeline.raise_other = True
    result = run(VALID)
    assert result["error"] == "generation failed: RuntimeError. See worker logs for detail."
    assert "something else broke" not in str(result)  # the message stays in the logs
    assert "traceback" not in str(result).lower()
    assert "images" not in result


def test_empty_input_object_is_rejected(worker):
    assert rejected(worker.handler({"id": "t", "input": {}}))


def test_missing_input_key_is_rejected(worker):
    assert rejected(worker.handler({"id": "t"}))


@pytest.mark.parametrize(
    "bad_input",
    [
        pytest.param("a string", id="string"),
        pytest.param(42, id="int"),
        pytest.param(3.5, id="float"),
        pytest.param([{"prompt": "x"}], id="list"),
        pytest.param(True, id="bool"),
    ],
)
def test_non_dict_input_is_rejected_not_crashed(worker, bad_input):
    """rp_validator crashes on non-dict input (TypeError while indexing), and a
    crash here hands the caller a traceback plus the worker hostname and id."""
    result = worker.handler({"id": "t", "input": bad_input})
    assert rejected(result)
    assert "must be a JSON object" in result["error"]


def test_bignum_guidance_scale_is_rejected_not_crashed(run):
    """runpod 1.11.0's int->float coercion catches only TypeError, so
    float(10**400) raises OverflowError inside rp_validator.validate itself,
    one call earlier than the width/height guard. Without this guard a caller
    could crash the worker deterministically."""
    result = run({"prompt": "x", "guidance_scale": 10**400})
    assert rejected(result)
    assert "traceback" not in str(result).lower()


# --------------------------------------------------------------------------
# the ~20 MiB result cap
#
# Runpod discards larger results at write time and the caller still sees
# COMPLETED, with no `output` key and the GPU time billed. Measured on the live
# endpoint: a 20,964,000-byte response was delivered; larger ones were dropped.
# --------------------------------------------------------------------------


def _sized_encoder(worker, monkeypatch, png_size, jpeg_size):
    """Pin the encoded size per image and per format.

    JPEG measures about 4x smaller than PNG at the same dimensions on the real
    endpoint (5.5 MB vs 21 MB at 4x1536), which is why the fallback is worth
    attempting.
    """
    monkeypatch.setattr(
        worker, "_encode",
        lambda image, fmt: "A" * (jpeg_size if fmt == "jpeg" else png_size),
    )


def test_oversized_png_falls_back_to_jpeg(worker, monkeypatch, run):
    """The GPU time is spent before the size is known, so an oversized PNG is
    re-encoded as JPEG instead of being thrown away."""
    cap = worker.MAX_PAYLOAD_BYTES
    _sized_encoder(worker, monkeypatch, png_size=cap // 2 + 1, jpeg_size=cap // 8)

    result = run({"prompt": "x", "num_images": 2, "output_format": "png"})

    assert "error" not in result
    assert result["parameters"]["output_format"] == "jpeg"
    assert any("png -> jpeg" in a for a in result["adjustments"])


def test_oversized_even_as_jpeg_is_a_clean_error_not_silent_loss(worker, monkeypatch, run):
    """If even the JPEG is over the cap, return an error. Otherwise Runpod drops
    the output at write time and the caller sees COMPLETED with no images."""
    cap = worker.MAX_PAYLOAD_BYTES
    _sized_encoder(worker, monkeypatch, png_size=cap, jpeg_size=cap)

    result = run({"prompt": "x", "num_images": 4, "output_format": "jpeg"})

    assert "error" in result
    assert "over the" in result["error"] and "MiB" in result["error"]
    assert "images" not in result


def test_payload_within_the_cap_is_untouched(run):
    """The guard must not disturb the 99% case: format and bytes stay unchanged."""
    result = run({"prompt": "x", "output_format": "png"})

    assert result["parameters"]["output_format"] == "png"
    assert result["payload_base64_bytes"] == sum(len(i) for i in result["images"])
    assert "adjustments" not in result


def test_reported_size_matches_the_bytes_after_a_format_switch(worker, monkeypatch, run):
    """payload_base64_bytes has to describe the JPEGs that were returned, not
    the PNGs that were discarded."""
    cap = worker.MAX_PAYLOAD_BYTES
    _sized_encoder(worker, monkeypatch, png_size=cap // 2 + 1, jpeg_size=cap // 8)

    result = run({"prompt": "x", "num_images": 2, "output_format": "png"})

    assert result["parameters"]["output_format"] == "jpeg"
    assert result["payload_base64_bytes"] == sum(len(i) for i in result["images"])
    assert result["payload_base64_bytes"] == 2 * (cap // 8)


# --------------------------------------------------------------------------
# boolean rejection, snapped error messages, worker recycling
# --------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["num_inference_steps", "num_images", "seed", "width"])
def test_booleans_are_rejected(run, field):
    """isinstance(True, int) is True in Python, so without an explicit check
    {"num_inference_steps": true} would run a real one-step generation."""
    result = run({"prompt": "x", field: True})
    assert rejected(result)
    assert "boolean" in result["error"]


def test_rejection_reports_the_requested_dimension(run):
    """width=100 snaps to 96 before the bounds check. The error has to name the
    value the caller sent, not the one it snapped to."""
    result = run({"prompt": "x", "width": 100})
    assert rejected(result)
    assert "got 100" in result["error"]
    assert "snaps to 96" in result["error"]


def test_cuda_looking_failures_ask_for_a_worker_refresh(run, pipeline):
    """A device assert or illegal memory access poisons the CUDA context for the
    whole process, and every later job on the worker then fails instantly.
    refresh_worker tells the platform to replace the worker."""
    pipeline.raise_exc = RuntimeError("CUDA error: an illegal memory access was encountered")
    result = run(VALID)
    assert result["refresh_worker"] is True
    assert "illegal memory" not in result["error"]  # message stays in the logs
    assert "traceback" not in str(result).lower()


def test_ordinary_failures_do_not_recycle_the_worker(run, pipeline):
    """A transient non-CUDA error should not pay a 17 s cold start."""
    pipeline.raise_other = True
    result = run(VALID)
    assert "refresh_worker" not in result


def test_encoding_failures_return_a_generic_error(worker, monkeypatch, run):
    """Encoding is the one per-request stage after generation. An exception
    escaping it would hand the caller a traceback plus the worker hostname."""

    def boom(image, fmt):
        raise MemoryError("encoder ran out of memory")

    monkeypatch.setattr(worker, "_encode", boom)
    result = run(VALID)
    assert result["error"] == "encoding failed: MemoryError. See worker logs for detail."
    assert "traceback" not in str(result).lower()
    assert "images" not in result


def test_bad_worker_concurrency_refuses_to_start(monkeypatch):
    """WORKER_CONCURRENCY is parsed at import. A bad value should stop the worker
    before the model loads, not crash main() seven seconds later."""
    try:
        monkeypatch.setenv("WORKER_CONCURRENCY", "four")
        sys.modules.pop(WORKER_MODULE, None)
        with pytest.raises(RuntimeError, match="WORKER_CONCURRENCY"):
            importlib.import_module(WORKER_MODULE)
    finally:
        monkeypatch.delenv("WORKER_CONCURRENCY", raising=False)
        _reimport_handler()


def test_hub_fallback_pins_the_build_revision(monkeypatch, tmp_path):
    """The runtime download fallback fetches the same pinned revision the image
    was built from, not whatever the upstream default branch points at."""
    import os

    from src import model

    saved = os.environ["MODEL_PATH"]
    try:
        monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nowhere"))
        _reimport_handler()
        from conftest import LOAD_CALL

        assert LOAD_CALL["source"] == model.REPO_ID
        assert LOAD_CALL["revision"] == model.REVISION
    finally:
        monkeypatch.setenv("MODEL_PATH", saved)
        _reimport_handler()


def test_oom_does_not_recycle_the_worker(run, pipeline):
    """torch.OutOfMemoryError is caught before the generic branch, and OOM does
    not poison the CUDA context, so no worker refresh is requested even though
    the message contains "CUDA"."""
    pipeline.raise_oom = True
    result = run(VALID)
    assert "out of GPU memory" in result["error"]
    assert "refresh_worker" not in result


def test_worker_concurrency_reaches_the_sdk_config(monkeypatch):
    """WORKER_CONCURRENCY=4 must put a concurrency_modifier into the config
    handed to runpod.serverless.start; the default of 1 must not."""
    import runpod

    captured: dict = {}
    monkeypatch.setattr(runpod.serverless, "start", lambda config: captured.update(config))
    try:
        monkeypatch.setenv("WORKER_CONCURRENCY", "4")
        module = _reimport_handler()
        module.main()
        assert captured["concurrency_modifier"](0) == 4

        captured.clear()
        monkeypatch.delenv("WORKER_CONCURRENCY", raising=False)
        module = _reimport_handler()
        module.main()
        assert "concurrency_modifier" not in captured
    finally:
        monkeypatch.delenv("WORKER_CONCURRENCY", raising=False)
        _reimport_handler()


def test_cublas_failures_without_cuda_text_still_refresh(run, pipeline, monkeypatch):
    """CUBLAS_STATUS_EXECUTION_FAILED carries no 'cuda' substring, so the text
    match alone would leave a poisoned worker serving failures until idle-out.
    The context probe catches what the text cannot."""

    def poisoned(*args, **kwargs):
        raise RuntimeError("device-side assert triggered")

    pipeline.raise_exc = RuntimeError("CUBLAS_STATUS_EXECUTION_FAILED during GEMM")
    monkeypatch.setattr(sys.modules["torch"], "zeros", poisoned)
    result = run(VALID)
    assert result["refresh_worker"] is True
    assert "CUBLAS" not in result["error"]  # detail stays in the worker logs


def test_oom_empties_the_allocator_cache(run, pipeline):
    """After OOM the worker keeps serving; a fragmented allocator must not be
    what fails the next request."""
    from conftest import EMPTY_CACHE_CALLS

    before = len(EMPTY_CACHE_CALLS)
    pipeline.raise_oom = True
    run(VALID)
    assert len(EMPTY_CACHE_CALLS) == before + 1


def test_build_id_is_echoed(run, worker):
    """The response must identify the build it came from: rolling releases keep
    stale workers serving the old image while the console shows the new one."""
    assert run(VALID)["worker"]["build"] == worker.BUILD_ID == "dev"


def test_success_log_carries_the_job_id(run, capsys):
    """Support starts from a job id; a log line without one is timestamp
    archaeology."""
    run(VALID)
    assert "job=test" in capsys.readouterr().out


def test_runpod_cache_prefers_the_pinned_revision(worker, monkeypatch, tmp_path):
    """Two staged snapshots: the newer one is the wrong revision. Loading it
    silently would break the reproducibility contract only for the cache path."""
    import os

    from src.model import REVISION

    snapshots = (
        tmp_path
        / "hub"
        / ("models--" + worker.MODEL_REPO_ID.replace("/", "--"))
        / "snapshots"
    )

    def stage(name, mtime):
        snap = snapshots / name
        (snap / "transformer").mkdir(parents=True)
        (snap / "model_index.json").write_text("{}")
        os.utime(snap, (mtime, mtime))
        return snap

    stage("f" * 40, mtime=2_000_000_000)  # newest by mtime, wrong revision
    pinned = stage(REVISION, mtime=1_000_000_000)

    monkeypatch.setattr(worker, "MODEL_PATH", str(tmp_path / "nowhere"))
    monkeypatch.setattr(worker, "RUNPOD_CACHE_HUB", str(tmp_path / "hub"))
    source, strategy = worker._resolve_model()
    assert strategy == "runpod_cache"
    assert source == str(pinned)
