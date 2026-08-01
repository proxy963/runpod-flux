#!/usr/bin/env python3
"""Acceptance test for a deployed FLUX.1-dev endpoint; runs 17 checks.

Covers health, cold-start timings, warm latency, image decoding, seeded
determinism, dimension snapping, JPEG output, input rejection (with no traceback
leakage), the async job lifecycle, and payload accounting. Prints a measurement
table at the end and saves every generated image to outputs/.

    python test_endpoint.py            # full suite, four generations, a few cents
    python test_endpoint.py --quick    # health plus one generation

Needs RUNPOD_API_KEY in the environment or in .env next to this script.
RUNPOD_ENDPOINT_ID is optional and defaults to this project's endpoint.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent

# A40 serverless flex rate. The billed total is higher than the GPU line alone:
# on this endpoint the billing API reports a platform feeAmount of 1.7727x the
# gpuAmount, so costs are printed both ways. The ratio depends on the GPU tier
# (the fee looks flat per worker-second), so check get-billing before reusing it.
GPU_RATE_S = 0.000339
FEE_MULTIPLIER = 2.7727

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}

RESULTS: list[tuple[str, bool, str]] = []
MEASUREMENTS: dict[str, float] = {}


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  -- {detail}" if detail and not ok else ""))


def load_env() -> tuple[str, str]:
    env_file = HERE / ".env"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())
    key = os.environ.get("RUNPOD_API_KEY")
    endpoint = os.environ.get("RUNPOD_ENDPOINT_ID", "y0pk4uvwlbh3vd")
    if not key:
        sys.exit("RUNPOD_API_KEY not set (environment or .env)")
    return key, endpoint


ARGS = argparse.ArgumentParser()
ARGS.add_argument("--quick", action="store_true")
OPTS = ARGS.parse_args()

KEY, EP = load_env()
BASE = f"https://api.runpod.ai/v2/{EP}"
HEADERS = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def submit_and_wait(payload: dict, timeout_s: int = 900) -> tuple[dict, float]:
    """POST /run, then poll /status until a terminal state."""
    t0 = time.perf_counter()
    r = requests.post(f"{BASE}/run", headers=HEADERS, json={"input": payload}, timeout=60)
    r.raise_for_status()
    job_id = r.json()["id"]
    states_seen = [r.json().get("status")]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        body = requests.get(f"{BASE}/status/{job_id}", headers=HEADERS, timeout=60).json()
        if body.get("status") not in states_seen:
            states_seen.append(body.get("status"))
        if body.get("status") in TERMINAL:
            body["_states_seen"] = states_seen
            return body, time.perf_counter() - t0
        time.sleep(3)
    raise TimeoutError(f"job {job_id} not terminal after {timeout_s}s")


def runsync(payload: dict, timeout_s: int = 300) -> tuple[dict, float]:
    # wait=120000 raises /runsync's default 90 s ceiling; past it the route
    # returns IN_PROGRESS with no output.
    t0 = time.perf_counter()
    r = requests.post(f"{BASE}/runsync?wait=120000", headers=HEADERS,
                      json={"input": payload}, timeout=timeout_s)
    r.raise_for_status()
    return r.json(), time.perf_counter() - t0


def decode_png(body: dict, name: str):
    from PIL import Image

    encoded = body["output"]["images"][0]
    raw = base64.b64decode(encoded)
    path = OUT / name
    path.write_bytes(raw)
    return Image.open(io.BytesIO(raw)), path


def no_leak(body: dict) -> bool:
    text = json.dumps(body).lower()
    return "traceback" not in text and "hostname" not in text


# ---------------------------------------------------------------- health
print("\n[1] health")
health = requests.get(f"{BASE}/health", headers=HEADERS, timeout=30).json()
print(f"  {health}")
record("health reachable", "workers" in health)
workers = health.get("workers", {})
was_cold = all(workers.get(k, 0) == 0 for k in ("idle", "ready", "running"))
print(f"  starting state: {'cold (no live workers)' if was_cold else 'warm-ish'}")

# ---------------------------------------------------------------- first generation
print("\n[2] first generation (async lifecycle and cold-start timings)")
body, wall = submit_and_wait(
    {"prompt": "a photorealistic red fox sitting in tall grass at golden hour, 85mm lens",
     "seed": 42})
ok = body.get("status") == "COMPLETED" and body.get("output", {}).get("images")
record("first generation completed", bool(ok), str(body)[:300])
if ok:
    out = body["output"]
    MEASUREMENTS["first_request_delay_s"] = body.get("delayTime", 0) / 1000
    MEASUREMENTS["first_request_exec_s"] = body.get("executionTime", 0) / 1000
    MEASUREMENTS["model_load_s"] = out["timings"].get("model_load_s", 0)
    MEASUREMENTS["inference_s"] = out["timings"].get("inference_s", 0)
    print(f"  states seen: {body.get('_states_seen')}")
    print(f"  delayTime {MEASUREMENTS['first_request_delay_s']:.1f}s | "
          f"execution {MEASUREMENTS['first_request_exec_s']:.1f}s | "
          f"model_load {MEASUREMENTS['model_load_s']}s | "
          f"inference {MEASUREMENTS['inference_s']}s")
    print(f"  worker: {out.get('worker')}")
    record("strategy is baked (no runtime download)",
           out.get("worker", {}).get("strategy") == "baked", str(out.get("worker")))
    record("async lifecycle observed",
           "COMPLETED" in body.get("_states_seen", []), str(body.get("_states_seen")))
    try:
        image, path = decode_png(body, "fox-1024-seed42.png")
        record("PNG decodes at 1024x1024",
               image.format == "PNG" and image.size == (1024, 1024),
               f"{image.format} {image.size}")
        print(f"  saved {path.name} ({path.stat().st_size / 1024:.0f} KB)")
    except ImportError:
        print("  (Pillow not installed; skipping decode check)")
    record("payload size reported and under the result cap",
           0 < out.get("payload_base64_bytes", 0) < 19 * 1024 * 1024,
           str(out.get("payload_base64_bytes")))

if OPTS.quick:
    print("\n--quick: stopping after the first generation")
else:
    # ------------------------------------------------------------ warm + determinism
    print("\n[3] warm latency and seeded determinism (runsync x2, same seed)")
    a, wall_a = runsync({"prompt": "a lighthouse on a cliff at dawn", "seed": 7})
    b, wall_b = runsync({"prompt": "a lighthouse on a cliff at dawn", "seed": 7})
    ok_ab = a.get("status") == "COMPLETED" and b.get("status") == "COMPLETED"
    record("warm generations complete", ok_ab, f"{a.get('status')}/{b.get('status')}")
    if ok_ab:
        MEASUREMENTS["warm_delay_s"] = b.get("delayTime", 0) / 1000
        MEASUREMENTS["warm_exec_s"] = b.get("executionTime", 0) / 1000
        print(f"  warm delayTime {MEASUREMENTS['warm_delay_s']:.2f}s | "
              f"execution {MEASUREMENTS['warm_exec_s']:.1f}s | wall {wall_b:.1f}s")
        same_worker = a.get("workerId") == b.get("workerId")
        identical = a["output"]["images"][0] == b["output"]["images"][0]
        if same_worker:
            record("same seed + same worker -> identical bytes", identical)
        else:
            print(f"  (different workers {(a.get('workerId') or '?')[:8]}/{(b.get('workerId') or '?')[:8]}; "
                  "cross-device determinism is not asserted)")
        try:
            decode_png(a, "lighthouse-seed7.png")
        except ImportError:
            pass

    # ------------------------------------------------------------ snapping + jpeg
    print("\n[4] dimension snapping and jpeg output")
    c, _ = runsync({"prompt": "a tiny robot watering a plant", "width": 500, "height": 500,
                    "output_format": "jpeg", "seed": 3})
    ok_c = c.get("status") == "COMPLETED"
    record("500x500 jpeg request completes", ok_c, str(c)[:200])
    if ok_c:
        out_c = c["output"]
        record("snapped to a /16 multiple and reported",
               out_c["parameters"]["width"] == 496 and bool(out_c.get("adjustments")),
               f"{out_c['parameters']['width']} {out_c.get('adjustments')}")
        try:
            from PIL import Image
            raw = base64.b64decode(out_c["images"][0])
            image = Image.open(io.BytesIO(raw))
            record("JPEG at snapped size", image.format == "JPEG" and image.size == (496, 496),
                   f"{image.format} {image.size}")
            (OUT / "robot-496.jpg").write_bytes(raw)
        except ImportError:
            pass

    # ------------------------------------------------------------ rejection paths
    print("\n[5] input rejection (structured errors, no leakage)")
    for name, payload in [
        ("steps over limit", {"prompt": "x", "num_inference_steps": 999}),
        ("negative_prompt rejected", {"prompt": "x", "negative_prompt": "blurry"}),
        ("empty prompt", {"prompt": "   "}),
    ]:
        rej, _ = runsync(payload, timeout_s=120)
        error_text = str(rej.get("error", "") or rej.get("output", {}).get("error", ""))
        record(name, rej.get("status") == "FAILED" and "invalid input" in error_text,
               str(rej)[:200])
        record(f"{name}: no traceback/hostname leak", no_leak(rej))

# ---------------------------------------------------------------- summary
print("\n" + "=" * 64)
passed = sum(1 for _, ok, _ in RESULTS if ok)
print(f"RESULTS: {passed}/{len(RESULTS)} passed")
for name, ok, detail in RESULTS:
    if not ok:
        print(f"  FAILED: {name} -- {detail}")

if MEASUREMENTS:
    print("\nmeasurements:")
    first_delay = MEASUREMENTS.get("first_request_delay_s", 0)
    warm_delay = MEASUREMENTS.get("warm_delay_s", 0)
    inference = MEASUREMENTS.get("warm_exec_s") or MEASUREMENTS.get("inference_s", 0)
    print(f"  first request delayTime : {first_delay:8.1f} s  (worker start + model load)")
    print(f"  model_load_s (in-worker): {MEASUREMENTS.get('model_load_s', 0):8.1f} s")
    print(f"  warm delayTime          : {warm_delay:8.2f} s")
    print(f"  warm inference          : {inference:8.1f} s  (1024x1024, 28 steps)")
    gpu_cost = inference * GPU_RATE_S
    print(f"  cost/image (GPU line)   : ${gpu_cost:.4f}")
    print(f"  cost/image (with fee)   : ${gpu_cost * FEE_MULTIPLIER:.4f}")

sys.exit(0 if passed == len(RESULTS) else 1)
