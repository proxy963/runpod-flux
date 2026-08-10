# FLUX.1-dev on Runpod Serverless

Text-to-image endpoint running [`black-forest-labs/FLUX.1-dev`](https://huggingface.co/black-forest-labs/FLUX.1-dev)
(bf16, full quality) as a Runpod serverless worker. The model weights are baked into the Docker
image, so workers never download anything at runtime.

<img src="samples/01-fox.png" alt="a red fox in tall grass at golden hour" width="480">

Measured on the deployed endpoint (NVIDIA A40):

| | |
|---|---|
| warm inference, 1024x1024, 28 steps | 30.3 s |
| cost per image, all-in | $0.0288 |
| cold start on a cached host | 17 s, of which 7.0 s is the model load |

## Use it

The first request after idle can cold-start, so use the async route and poll:

```bash
curl -s -X POST https://api.runpod.ai/v2/$EP/run \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d '{"input":{"prompt":"a red fox in tall grass at golden hour","seed":42}}'

curl -s https://api.runpod.ai/v2/$EP/status/$JOB_ID \
  -H "Authorization: Bearer $RUNPOD_API_KEY"
```

Warm requests can use `/runsync` directly. The response carries base64 PNGs plus timings:

```jsonc
{
  "output": {
    "images": ["iVBORw0K..."],
    "parameters": {"prompt": "...", "seed": 42, "width": 1024, "height": 1024},
    "timings": {"inference_s": 30.1, "seconds_per_image": 30.1, "model_load_s": 7.01},
    "payload_base64_bytes": 1516032,
    "worker": {"strategy": "baked", "gpu": "NVIDIA A40", "memory_mode": "resident"}
  }
}
```

### Recipes

`images` is base64 PNG, so every example pipes it straight to a file. You need nothing beyond
`curl`, `jq` and `base64`. Set two variables first:

```bash
export EP=y0pk4uvwlbh3vd
export RUNPOD_API_KEY=...
```

One caveat before the examples: `/runsync` waits for the result, but only 90 seconds by
default. Past that it returns `{"status": "IN_PROGRESS"}` with no `output` and no error, and a
naive pipeline writes an empty file. A cold start or a multi-image request can cross that line,
so the `/runsync` examples below pass `?wait=180000`, and the long-running ones (3 and 5) poll
`/status` instead, which has no ceiling.

**1. Simplest: a prompt in, an image out**

```bash
curl -s -X POST "https://api.runpod.ai/v2/$EP/runsync?wait=180000" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d '{"input":{"prompt":"a red fox in tall grass at golden hour"}}' \
  | jq -r '.output.images[0]' | base64 -d > fox.png
```

<img src="samples/01-fox.png" alt="a red fox in tall grass at golden hour" width="320">

No seed was given, so the handler draws one and returns it in `parameters.seed`. Reuse it to
regenerate the same image.

**2. Reproducible: same seed, byte-identical image (same worker / GPU class)**

```bash
curl -s -X POST "https://api.runpod.ai/v2/$EP/runsync?wait=180000" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d '{"input":{"prompt":"a lighthouse on a cliff at dawn","seed":7}}' \
  | jq -r '.output.images[0]' | base64 -d > lighthouse.png
```

<img src="samples/02-lighthouse.png" alt="a lighthouse on a cliff at dawn, seed 7" width="320">

**3. Four variations in one request**

One prompt, four different starting noises, denoised together. A 4-image request runs about
116 s, past any reasonable `/runsync` window, so this one submits async and polls:

```bash
JOB=$(curl -s -X POST https://api.runpod.ai/v2/$EP/run \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d '{"input":{"prompt":"a snow leopard on a rocky ledge","num_images":4,"seed":1234}}' \
  | jq -r .id)

while true; do
  STATUS=$(curl -s https://api.runpod.ai/v2/$EP/status/$JOB \
    -H "Authorization: Bearer $RUNPOD_API_KEY" | jq -r .status)
  case "$STATUS" in COMPLETED|FAILED|CANCELLED|TIMED_OUT) break ;; *) sleep 3 ;; esac
done

curl -s https://api.runpod.ai/v2/$EP/status/$JOB \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  | jq -r '.output.images[]' | { i=0; while read -r b64; do
      i=$((i+1)); echo "$b64" | base64 -d > "leopard-$i.png"
    done; }
```

<p>
<img src="samples/03-leopard-1.png" width="160"> <img src="samples/03-leopard-2.png" width="160">
<img src="samples/03-leopard-3.png" width="160"> <img src="samples/03-leopard-4.png" width="160">
</p>

Same subject, four compositions. (Two shell details: the loop breaks on any terminal state, so a
failed job cannot poll forever, and the counter increments on its own line because
`$((i=i+1))` inside the redirect would run in the pipeline's subshell and overwrite one file
four times.)

**4. Portrait, fewer steps, JPEG out**

Time scales linearly with `num_inference_steps`, so 14 steps costs half of 28.

```bash
curl -s -X POST "https://api.runpod.ai/v2/$EP/runsync?wait=180000" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d '{"input":{"prompt":"a tiny robot watering a plant","width":768,"height":1024,
       "num_inference_steps":14,"output_format":"jpeg"}}' \
  | jq -r '.output.images[0]' | base64 -d > robot.jpg
```

<img src="samples/04-robot.jpg" alt="a tiny robot watering a plant, 768x1024 jpeg" width="240">

**5. Cold start: submit async, poll, save**

`/run` returns a job id immediately, so a worker start never holds a connection open.

```bash
JOB=$(curl -s -X POST https://api.runpod.ai/v2/$EP/run \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d '{"input":{"prompt":"a brass compass on an old map","seed":42}}' | jq -r .id)

while true; do
  STATUS=$(curl -s https://api.runpod.ai/v2/$EP/status/$JOB \
    -H "Authorization: Bearer $RUNPOD_API_KEY" | jq -r .status)
  case "$STATUS" in COMPLETED|FAILED|CANCELLED|TIMED_OUT) break ;; *) sleep 3 ;; esac
done

curl -s https://api.runpod.ai/v2/$EP/status/$JOB \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  | jq -r '.output.images[0]' | base64 -d > compass.png
```

<img src="samples/05-compass.png" alt="a brass compass on an old map, seed 42" width="320">

**6. Timings and cost instead of pixels**

```bash
curl -s -X POST "https://api.runpod.ai/v2/$EP/runsync?wait=180000" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d '{"input":{"prompt":"a paper boat on a puddle","num_inference_steps":8,"width":512,"height":512}}' \
  | jq '{status, delayTime, executionTime, timings: .output.timings, worker: .output.worker}'
```

**7. What a rejected request looks like**

Out-of-range values are rejected and the error names the field.

```bash
curl -s -X POST "https://api.runpod.ai/v2/$EP/runsync?wait=180000" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d '{"input":{"prompt":"x","num_inference_steps":999}}' | jq '{status, error}'
```

The recipes need `jq` (`brew install jq` / `apt install jq`). Without it, or on Windows, this
does the same job with plain Python:

```python
import base64, json, os, urllib.request

EP = os.environ["EP"]
KEY = os.environ["RUNPOD_API_KEY"]
req = urllib.request.Request(
    f"https://api.runpod.ai/v2/{EP}/runsync?wait=180000",
    data=json.dumps({"input": {"prompt": "a red fox in tall grass", "seed": 42}}).encode(),
    headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
)
body = json.load(urllib.request.urlopen(req))
open("fox.png", "wb").write(base64.b64decode(body["output"]["images"][0]))
```

Returning base64 in the response body keeps this a single self-contained endpoint: there is
no bucket or extra credential, and only `curl` is needed to see an image.
It stops scaling at the result-size limit described below, so a production version would upload
to object storage and return presigned URLs instead. The Runpod SDK already ships that path:
`runpod.serverless.utils.rp_upload.upload_image()` uploads the file and returns a presigned URL
with a 7-day expiry, configured entirely through `BUCKET_ENDPOINT_URL`, `BUCKET_ACCESS_KEY_ID`
and `BUCKET_SECRET_ACCESS_KEY`. That also removes the size ceiling, because the response becomes
a short URL instead of megabytes of base64.

### Inputs

| field | default | range |
|---|---|---|
| `prompt` (required) | none | 1-4000 chars |
| `num_inference_steps` | 28 | 1-50 |
| `guidance_scale` | 3.5 | 0-20 |
| `width`, `height` | 1024 | 256-1536, snapped to /16 |
| `seed` | random, echoed in the response | 0 to 2^32-1 |
| `num_images` | 1 | 1-4 |
| `output_format` | `png` | `png`, `jpeg` |

Out-of-range values are rejected, not clamped. Booleans are rejected too, even though Python
treats `true` as `1`. There is no `negative_prompt`: the pinned pipeline accepts one but
silently ignores it unless `true_cfg_scale > 1`, and true CFG runs the transformer twice per
denoising step (~2x cost). Rejecting beats a silent no-op; exposing it would be a versioned
schema change (`negative_prompt` + `true_cfg_scale` validated together) priced accordingly.

### The result-size cap, and why the handler enforces its own

Runpod silently discards results larger than about 20 MiB. The worker posts the finished job
to `job-done`, the platform answers `400`, and the caller gets `HTTP 200` with
`"status": "COMPLETED"` and no `output` key at all, on `/runsync` and on `/status` both. The
GPU time is billed in full and the images are never delivered. From the worker log of a dropped request:

```
[handler] 4 image(s) at 1536x1536, 8 steps, 80.87s
ERROR  Failed to return job results. | 400, message='Bad Request', url='.../job-done/...'
INFO   Finished.
```

The SDK catches that error and only logs it, without reflecting it in the job status
(`rp_http.py`, `_handle_result`). Its own size warning cannot fire either:
`rp_tips.check_return_size` measures the response dict with `sys.getsizeof()`, which returns
184 bytes no matter how much data the dict holds. This is the same defect as
[runpod-python#309](https://github.com/runpod/runpod-python/issues/309), still open upstream.

So this handler measures the encoded payload itself, after generation:

| encoded size | what happens |
|---|---|
| up to 19 MiB | returned unchanged |
| over 19 MiB, PNG requested | re-encoded as JPEG, noted in `adjustments` |
| over 19 MiB even as JPEG | structured error naming the size |

I chose to re-encode rather than reject because the size is only known after the work is
done, and that work is already billed (about 81 s for the 4x1536 case). The caller sees exactly what
happened:

```json
"adjustments": ["output_format png -> jpeg (19.9 MiB would exceed the 19 MiB result limit ...)"]
```

Only one accepted request is big enough to trigger this: `num_images: 4` at 1536x1536 in PNG,
about 21 MB (20 MiB). Everything else clears the limit easily (4x1024 PNG is 11.3 MB, 3x1536 PNG is
16.7 MB, 4x1536 JPEG is 5.5 MB), so 19 MiB sits in the gap with room for the JSON wrapper and
for PNG size varying with image content.

Two details about the limit itself. The documentation says 20 MB, but responses
of 20.718 MB and 20.964 MB were both delivered intact in my tests, so the real boundary is
20 MiB (20,971,520 bytes) and the documented figure understates the headroom. And the limit
applies when the worker writes the result, not later when the client fetches it, which is why
`/status` cannot recover a dropped result either.

## How it is built and deployed

The upstream repo is 57.89 GB because it ships the weights twice, as a single-file checkpoint
and again in the sharded diffusers layout. Only the diffusers layout (33.75 GB) is baked;
`src/model.py` pins the exact revision and verifies the downloaded tree during the build. The
finished image is a 27.65 GB compressed pull, about 43 GB on disk.

1. Accept the FLUX.1-dev license on Hugging Face. It is a non-commercial license and the repo
   is gated per user, so the build needs a read token from an account that accepted it:
   put `HF_TOKEN=...` in `.env`.
2. Preflight (token, license gate, size audit; downloads nothing):
   ```bash
   python src/model.py check
   ```
3. Build and push. The token enters as a BuildKit secret and never lands in a layer:
   ```bash
   export HF_TOKEN=hf_...
   docker build --target full --platform linux/amd64 \
     --secret id=hf_token,env=HF_TOKEN \
     --build-arg BUILD_ID=0.0.3 -t <you>/flux-serverless:0.0.3 .
   docker push <you>/flux-serverless:0.0.3
   ```
   Tags are immutable releases (see Versions below); `BUILD_ID` is echoed as
   `worker.build` in every response, so a rollout is verified from the data path rather
   than the console, which keeps showing the new version while stale workers drain.
   Keep the Docker Hub repository private: the image contains the FLUX.1-dev weights, and the
   license does not allow redistributing them publicly. The endpoint pulls it with a registry
   credential (Runpod console, Settings, Container Registry Auth).
4. Runpod console, Serverless, New Endpoint, import the image. Settings used here:
   48 GB GPUs (A40/A6000 first, L40S fallback), 0 active / 3 max workers, idle timeout 5 s
   (the default; the cost figures below assume it), execution timeout 600 s or more, container
   disk 5 GB, FlashBoot on, no data-center pin. Image layers live on the host rather than the
   container disk, and nothing downloads at runtime, so the small disk is enough.

On the execution timeout: the slowest request the validator accepts (4 images, 1536x1536,
50 steps) runs about 505 s, so a timeout below that lets the API accept jobs that are billed
and then killed. This endpoint uses 800 s.

Code changes rebuild and push in seconds. The weights live in their own image layers below the
code layer, and they are downloaded in a separate build stage that only depends on
`src/model.py`, so neither a handler edit nor a requirements bump re-downloads 34 GB.

## Tests

```bash
uv sync && uv run pytest tests -q      # offline suite; no GPU (torch/diffusers stubbed)
python test_endpoint.py                # 17 checks against a live endpoint
python handler.py --test               # one real generation; needs a 48 GB GPU
python handler.py --rp_serve_api       # the SDK's local HTTP clone of the endpoint (GPU)
```

## Measurements

All numbers from the deployed endpoint, NVIDIA A40, via `test_endpoint.py`:

| | measured |
|---|---|
| First worker on a fresh host (image pull) | not paid here, because Runpod pre-staged the image during deploy. Measured separately on five fresh hosts: 18.6 s to 1380 s for the 27.65 GB image. Pre-staging hid this cost here |
| Container start on a cached host | 17 s delayTime: boot, torch import, and a 7.0 s model load (33.75 GB from host NVMe) |
| Back-to-back warm request | 0.14 s delayTime |
| Resume after an idle gap | about 1.1 s, flat across gaps of 3, 6, 12 and 20 minutes (5 requests, 3 different workers). A full 17 s restart also happened once after only 10 minutes idle, so retention does not follow idle time predictably |
| Warm inference, 1024x1024, 28 steps | 30.3 s (about 1.08 s/step) |
| Cost per image, warm and back-to-back | $0.0104 GPU line, $0.0288 all-in |

Same seed plus same worker reproduces byte-identical images.

$0.0288 is a floor: it counts execution on an already-warm worker. Runpod bills worker-seconds,
so a cold start adds about 17 s of billed time and each request is followed by a 5 s idle tail.
Expect to pay somewhat more than $0.0288 per image in practice.

The billing API reports a separate `feeAmount` next to `gpuAmount`. On this endpoint the fee is
1.7727x the GPU line, stable to four decimals across every hourly bucket and across four
different A40 endpoints, so the all-in cost is 2.77x the GPU rate. That ratio is not a
percentage and it is not universal: across six GPU tiers on this account in one day it fell as
the GPU got more expensive (1.77 on an A40, 0.83 on an A100, 0.52 on an H100, 0.35 on an H200).
A flat per-worker-second platform fee of roughly $0.0006/s explains all four ratios at once,
and solving for that constant reproduces Runpod's published GPU rates independently. For
hardware choice this means the flat fee takes a larger share of the bill on cheaper GPUs, so
their per-image saving is smaller than the hourly price difference suggests.

### GPU choice

The same image, prompt and seed, 1024x1024 at 28 steps, six samples per tier with the first
two discarded. Results are grouped by the GPU the worker actually reported, because every
Runpod pool mixes SKUs.

| GPU | s/image | vs A40 | $/image | batch-4 gain |
|---|---|---|---|---|
| H200 | 6.47 | 4.68x | 0.0107 | 1.05x |
| H100 80GB | 6.71 | 4.51x | 0.0085 | 1.06x |
| A100-SXM4-80GB | 13.75 | 2.20x | 0.0104 | 1.03x |
| L40S | 15.89 | 1.91x | 0.0089¹ | 0.86x |
| A40 (this endpoint) | 30.27 | 1.00x | 0.0103 | 1.03x |

¹ Priced off the L40S's sustained 18.3 s rather than its isolated 15.9 s. It was the only card
that slowed under sustained load, seen in two independent measurements; it is a 350 W passive
card, while the 300 W A40 showed no decay at all. The $/image column is s/image times the
tier's serverless rate; the Measurements table's $0.0104 uses the billed executionTime
(30.6 s), which also covers encoding.

The H100 beats the A40 on both counts: 4.5x faster and 18% cheaper per image. I chose the A40
at deploy time because it was the only 48 GB tier with MEDIUM availability that day. A redeploy
based on these numbers would use the H100 pool when it has availability.

Two more results from the same experiment:

- Bigger GPUs do not absorb concurrency. The batch-4 gain is 1.03x to 1.06x on every card from
  the A40 to the H200; a single 1024x1024 stream saturates all of them. Throughput comes from
  faster single images and more workers; packing more work onto one card gains 3 to 6%.
- The torch build inside the image decides which GPUs you may rent. This deployed build
  (0.0.1) is torch 2.6.0+cu124, compiled architectures sm_50-90: on a Blackwell card it
  crash-loops with zero container output — measured as 7 restarts in 95 s and $0.10 billed
  for no jobs. The 0.0.2 build pins torch 2.11.0+cu128 (sm_75-120) and runs Ampere through
  Blackwell from one image; its measurements follow.

### Blackwell, measured (0.0.2: torch 2.11.0 + cu128)

The cu128 rebuild makes Blackwell schedulable, so the tier question was re-measured with
every card on the same 0.0.2 image — H100 and A40 re-baselined too, because torch 2.11
alone is worth 3-6% (A40 30.27 -> 28.50 s, H100 6.71 -> 6.49 s) and numbers do not compare
across builds.

| GPU | s/image | serverless $/hr | all-in $/image | batch-4 gain |
|---|---|---|---|---|
| B200 (180 GB, sm_100) | 3.76 | 8.64 | 0.0113 | 0.98x |
| H100 80GB | 6.49 | 4.55 | 0.0121 | 1.04x |
| RTX PRO 6000 (96 GB, sm_120) | 8.81 | 3.49 | 0.0138 | 0.96x |
| A40 (this endpoint) | 28.50 | 1.22 | 0.0268 | 1.05x |

The B200 replaces the H100 as the production recommendation: 1.73x faster and about 7%
cheaper all-in. On the GPU line alone the H100 is still narrowly cheaper ($0.0082 vs
$0.0090 per image); the flat per-second platform fee flips the order because it prices
seconds and the B200 uses the fewest — the same mechanism that flipped A40 -> H100, one
tier further. Billing confirms the flat-fee model extends to Blackwell: fee/GPU ratios of
0.27 (B200) and 0.67 (RTX PRO 6000) are exactly what ~$0.0006/worker-second predicts over
each tier's rate. Batching stays a non-lever on Blackwell (0.96-1.05x) — four GPU
generations in a row now. Caveats: one worker, one host, about seven minutes of load per
tier, and B200 capacity was graded Low — the benchmark's first B200 job sat THROTTLED for
31 minutes before a card freed up, which matters if you plan to burst-scale on that tier.

For comparison, Runpod's managed FLUX.1-dev endpoint charges about $0.021 per 1024x1024 image,
which is cheaper than this one. A custom endpoint gets you pinned weights, a fixed revision, and
control over pre- and post-processing. At this scale it does not lower the unit price.

Billing buckets lag by an hour or more, so same-day spend cannot be reconciled in real time.

### Why it does not batch across requests

`num_images` batches inside a single request, but that is a diffusers convenience; the
measurements below show it adds almost no throughput. Measured on the same warm A40 worker:

| batch | inference | per image |
|---|---|---|
| 1 | 29.9 s | 29.9 s |
| 2 | 59.2 s | 29.6 s |
| 4 | 115.8 s | 29.0 s |

The gain is 3% at batch 4. FLUX at 1024x1024 already saturates the GPU at batch 1: every step pushes about
4,600 tokens through a 12B transformer, so there is no idle compute left for a second image.
LLM token generation is the opposite case, where each token re-reads the whole model to do very
little arithmetic, and vLLM-style continuous batching exists to close that gap.

The prediction that batching would pay at lower resolutions was later measured true: at
512x512/28 steps, batch-4 gains 1.22x on the A40, 1.46x on the H100, and 2.1x on the
int8 4090 build — quantized inference benefits most because batching amortizes exactly the
per-matmul overhead int8 adds. The gain decays with size (up to 1.31x at 768, 1.08-1.18x at
1024, ~1.0x at 1536). Rule: batch small images, never bother at 1024 and above.

Worker warmth matters more: a cold start adds about 17 s of billed time. `concurrency_modifier`, which lets one worker claim several jobs, looks like it should
help with that. I tested it on two endpoints built from the same image, differing only in that
setting:

| | 4-job burst, max 1 worker | 4-job burst, max 3 workers |
|---|---|---|
| concurrency 1 | 19.5 s | 39.2 s |
| concurrency 4 | 16.2 s | 58.7 s |

It wins by 17% only when there is no spare worker to scale onto, and the saving there is
about 1.6 s of dispatch round-trips per job; compute time is unchanged. With room to scale it loses by 50%,
because claimed jobs make the queue look empty and the `QUEUE_DELAY` autoscaler never fires,
while one worker holds several queued jobs and another sits unused. It also inflates per-job
`executionTime` about 2.3x for identical work, since the clock starts when a job is claimed,
and a timeout sized for one job kills the whole claimed batch. This endpoint leaves it
at 1 (`WORKER_CONCURRENCY`, an endpoint environment variable).

## Versions

| tag | contents | status |
|---|---|---|
| `0.0.1` | torch 2.6.0+cu124 (sm_50-90) | **deployed** on the live endpoint |
| `0.0.2` | same handler, torch 2.11.0+cu128 (sm_75-120: adds Blackwell) | published and benchmarked, not deployed |
| main (unreleased) | 0.0.2 base plus: `worker.build` echo, job-id in every log line, CUDA context probe behind `refresh_worker` (catches cuBLAS-style errors with no "cuda" in the text), allocator cache release after OOM, pinned-revision preference on the cached-model path, exact-size weight manifest checked by `model.py verify`, pin-drift test | next build |

Every number in this README is from the deployed `0.0.1` unless the section says otherwise
(the Blackwell table is `0.0.2`). Tags are immutable: a release is a new tag, never a
re-push, because hosts with a cached digest see no reason to re-pull a moved tag.

## Files

| | |
|---|---|
| `handler.py` | entrypoint; imports `src.app` and calls `main()` |
| `src/app.py` | the worker: validation, generation, errors, timings. Loads the model at import |
| `src/model.py` | build-time only: `check` / `download --layer` / `verify` for the weights |
| `Dockerfile` | `slim` (no weights) and `full` (baked) targets |
| `requirements.txt` | worker dependencies, pinned; installed into the image |
| `test_input.json` | the payload used by `python handler.py --test` |
| `tests/` | offline suite; no GPU, torch and diffusers stubbed |
| `test_endpoint.py` | 17 acceptance checks against a live endpoint |
| `samples/` | the images the recipes above produced, numbered by recipe |
| `.env.example` | the environment variables to fill in |
| `.gitignore`, `.dockerignore` | keep secrets, caches and weights out of git and the build context |
| `pyproject.toml`, `uv.lock` | dependencies for the two test entry points (`uv sync`) |

`src/model.py` is kept separate from `src/app.py` because the Dockerfile copies only model.py
into the download stage. If the whole package were copied there, every edit to the worker would
invalidate 34 GB of weight layers.

Nothing in the repo carries a credential. `.env` is gitignored, and the Hugging Face token
reaches the build as a BuildKit secret without being written to any layer.
