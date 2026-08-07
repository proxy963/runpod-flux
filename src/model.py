#!/usr/bin/env python3
"""Which FLUX.1-dev files ship, plus the build-time fetch and verification.

    python src/model.py check                      # token + licence gate + size audit
    python src/model.py download --layer encoders  # ~9.9 GB
    python src/model.py download --layer transformer
    python src/model.py verify                     # complete and loadable?

Only used at build time; nothing here runs on a GPU. The worker is src/app.py.

The upstream repo is 57.89 GB because it publishes the weights twice: the
original single-file checkpoint and the sharded diffusers layout. FluxPipeline
reads only the latter, so filtering takes the download to 33.75 GB. `check`
asserts that against the live Hub without downloading anything.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time

REPO_ID = os.environ.get("MODEL_REPO_ID", "black-forest-labs/FLUX.1-dev")
MODEL_PATH = os.environ.get("MODEL_PATH", "/models/FLUX.1-dev")

# Written by download() from the Hub's per-file metadata, read back by verify().
# Size floors catch a missing shard; only exact sizes catch a truncated one.
MANIFEST_NAME = ".weights-manifest.json"

# Pinned so builds are reproducible and so the Dockerfile's two download RUNs
# cannot mix revisions if upstream pushes between them. `check` audits this
# exact revision. Override with MODEL_REVISION to bump it.
REVISION = os.environ.get("MODEL_REVISION", "3de623fc3c33e44ffbe2bad470d0f45bccf2eb21")

# Split into the groups the Dockerfile downloads as separate layers: two layers
# push faster and resume better than one 34 GB blob.
LAYERS = {
    "encoders": [  # ~9.9 GB: text stack, VAE, tokenizers, configs
        "model_index.json",
        "scheduler/*",
        "text_encoder/*",  # CLIP-L
        "text_encoder_2/*",  # T5-XXL
        "tokenizer/*",
        "tokenizer_2/*",
        "vae/*",
    ],
    "transformer": ["transformer/*"],  # ~23.8 GB, 3 shards
}
ALLOW_PATTERNS = [pattern for patterns in LAYERS.values() for pattern in patterns]

# Files the download filter skips, and why. Together they are 24.14 GB.
EXCLUDED = {
    "flux1-dev.safetensors": "duplicates transformer/",
    "ae.safetensors": "duplicates vae/",
    "dev_grid.jpg": "sample grid from the model card",
}

REQUIRED_DIRS = [
    "transformer",
    "text_encoder",
    "text_encoder_2",
    "tokenizer",
    "tokenizer_2",
    "vae",
    "scheduler",
]

# Below the floor means a shard is missing; above the ceiling means something was
# downloaded twice (e.g. a stray HF cache), which would double the image.
MIN_TOTAL_BYTES = 33_000_000_000
MAX_TOTAL_BYTES = 40_000_000_000

# Per-component floors: the total-size window cannot notice a lost 0.17 GB VAE
# next to a 23.8 GB transformer. Conservative (~70-90% of actual).
COMPONENT_FLOORS = {
    "transformer": 22_000_000_000,
    "text_encoder_2": 8_500_000_000,
    "text_encoder": 200_000_000,
    "vae": 130_000_000,
}

GB = 1000**3  # decimal, to match the Hugging Face UI, Docker, and Runpod


def load_dotenv() -> None:
    # .env sits at the project root, one level above this file.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, ".env")
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def get_token() -> str | None:
    load_dotenv()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "RUNPOD_HF_TOKEN_TEMP"):
        if os.environ.get(key):
            return os.environ[key]
    return None


def directory_size(path: str) -> int:
    return sum(
        os.path.getsize(os.path.join(root, name))
        for root, _, files in os.walk(path)
        for name in files
    )


def check() -> int:
    """Preflight for the image build: token validity, licence-gate access, and
    a size audit of the baked subset at the pinned revision. Downloads nothing.
    """
    token = get_token()
    if not token:
        print("FAIL: no HF token. Set HF_TOKEN in the environment or .env.", file=sys.stderr)
        return 1

    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    api = HfApi(token=token)
    try:
        who = api.whoami()
    except HfHubHTTPError as exc:
        print(f"FAIL: token rejected ({exc.response.status_code}).", file=sys.stderr)
        return 1
    print(f"[1/3] token valid   -> user={who.get('name')!r}")

    # A gated repo 403s for un-accepted licences, so a successful model_info call is itself the licence check.
    try:
        info = api.model_info(REPO_ID, revision=REVISION, files_metadata=True)
    except GatedRepoError:
        print(f"FAIL: {REPO_ID} is gated; accept the licence at", file=sys.stderr)
        print(f"      https://huggingface.co/{REPO_ID}", file=sys.stderr)
        return 1
    except RepositoryNotFoundError:
        print(f"FAIL: {REPO_ID}@{REVISION} not found.", file=sys.stderr)
        return 1
    print(f"[2/3] gate cleared  -> gated={info.gated!r}, {len(info.siblings)} files @ {REVISION[:12]}")

    included, skipped = [], []
    for sibling in info.siblings:
        size = sibling.size or 0
        matched = any(fnmatch.fnmatch(sibling.rfilename, p) for p in ALLOW_PATTERNS)
        (included if matched else skipped).append((sibling.rfilename, size))

    baked = sum(size for _, size in included)
    total = baked + sum(size for _, size in skipped)
    print(f"[3/3] size audit    -> baking {len(included)} of {len(info.siblings)} files\n")
    print(f"  full repo          {total / GB:9.2f} GB")
    print(f"  baked subset       {baked / GB:9.2f} GB")
    print(f"  saved by filtering {(total - baked) / GB:9.2f} GB\n")
    for name, size in sorted(skipped, key=lambda pair: -pair[1])[:3]:
        print(f"    skipping {size / GB:6.2f} GB  {name}  ({EXCLUDED.get(name, 'unused')})")

    # Enforce the same window verify() enforces post-download. Drift outside it
    # means the upstream repo layout changed; update LAYERS/EXCLUDED before
    # building.
    if not MIN_TOTAL_BYTES <= baked <= MAX_TOTAL_BYTES:
        print(
            f"\nFAIL: baked subset would be {baked / GB:.2f} GB, outside the expected "
            f"{MIN_TOTAL_BYTES / GB:.0f}-{MAX_TOTAL_BYTES / GB:.0f} GB window. "
            "The upstream layout has changed; update model.py before building.",
            file=sys.stderr,
        )
        return 1

    print("\nPASS - safe to build. Nothing was downloaded.")
    return 0


def download(layer: str, dest: str) -> int:
    token = get_token()
    if not token:
        print(
            "ERROR: HF_TOKEN is not set. FLUX.1-dev is gated, so the build needs a "
            "token that has accepted the licence:\n"
            "  docker build --secret id=hf_token,env=HF_TOKEN ...",
            file=sys.stderr,
        )
        return 1

    from huggingface_hub import snapshot_download

    patterns = ALLOW_PATTERNS if layer == "all" else LAYERS[layer]
    print(f"[download] {REPO_ID}@{REVISION[:12]} layer={layer} -> {dest}")
    started = time.perf_counter()
    snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=dest,
        allow_patterns=patterns,
        token=token,
        max_workers=8,
    )
    print(
        f"[download] layer={layer} done in {time.perf_counter() - started:.0f}s; "
        f"{dest} holds {directory_size(dest) / GB:.2f} GB"
    )

    # Record the Hub's exact per-file sizes for this layer, so verify() can catch a
    # truncated shard that still clears the coarse floors. Merged across layers:
    # the Dockerfile calls download twice into the same dest.
    from huggingface_hub import HfApi

    info = HfApi(token=token).model_info(REPO_ID, revision=REVISION, files_metadata=True)
    manifest_path = os.path.join(dest, MANIFEST_NAME)
    manifest: dict[str, int] = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    manifest.update(
        {
            sibling.rfilename: sibling.size
            for sibling in info.siblings
            if sibling.size and any(fnmatch.fnmatch(sibling.rfilename, p) for p in patterns)
        }
    )
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, sort_keys=True)
    print(f"[download] manifest holds {len(manifest)} file sizes")
    return 0


def verify(dest: str) -> int:
    """Check that the downloaded tree is complete and loadable. Runs at the end
    of the Dockerfile's download stage, so a bad download fails the build instead
    of surfacing at a cold start."""
    if not os.path.isdir(dest):
        print(f"FAIL: {dest} does not exist", file=sys.stderr)
        return 1

    problems = []
    index_path = os.path.join(dest, "model_index.json")
    if not os.path.isfile(index_path):
        problems.append(f"missing {index_path}")
    else:
        with open(index_path, encoding="utf-8") as handle:
            class_name = json.load(handle).get("_class_name")
        if class_name != "FluxPipeline":
            problems.append(f"model_index.json declares {class_name!r}, expected 'FluxPipeline'")

    print(f"verifying {dest}")
    for name in REQUIRED_DIRS:
        path = os.path.join(dest, name)
        if not os.path.isdir(path):
            problems.append(f"missing component directory: {name}/")
            continue
        size = directory_size(path)
        print(f"  {size / GB:7.2f} GB  {name}/")
        floor = COMPONENT_FLOORS.get(name, 0)
        if size < floor:
            problems.append(
                f"{name}/ holds {size:,} bytes, below its {floor:,} floor: "
                "a file inside it is missing or truncated."
            )

    manifest_path = os.path.join(dest, MANIFEST_NAME)
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as handle:
            expected = json.load(handle)
        matched = 0
        for rel, size in sorted(expected.items()):
            path = os.path.join(dest, rel)
            if not os.path.isfile(path):
                problems.append(f"manifest: {rel} is missing")
            elif os.path.getsize(path) != size:
                problems.append(
                    f"manifest: {rel} is {os.path.getsize(path):,} bytes, "
                    f"expected {size:,} — truncated or corrupted download."
                )
            else:
                matched += 1
        print(f"  manifest: {matched}/{len(expected)} files exact-size match")
    else:
        # Images built before the manifest existed still verify via the floors.
        print("  manifest: absent; relying on size floors only")

    total = directory_size(dest)
    print(f"  {'-' * 7}\n  {total / GB:7.2f} GB  total")

    if total < MIN_TOTAL_BYTES:
        problems.append(f"only {total:,} bytes; a shard is missing or truncated.")
    elif total > MAX_TOTAL_BYTES:
        problems.append(f"{total:,} bytes; something was downloaded twice.")

    for unwanted in ("flux1-dev.safetensors", "ae.safetensors"):
        if os.path.isfile(os.path.join(dest, unwanted)):
            problems.append(f"{unwanted} present; allow_patterns filtering has regressed")

    if problems:
        print("\nFAIL:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print("\nPASS - baked weights complete and loadable")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    downloader = sub.add_parser("download")
    downloader.add_argument("--layer", default="all", choices=[*LAYERS, "all"])
    downloader.add_argument("--dest", default=MODEL_PATH)
    verifier = sub.add_parser("verify")
    verifier.add_argument("--dest", default=MODEL_PATH)
    args = parser.parse_args()

    if args.command == "check":
        raise SystemExit(check())
    if args.command == "download":
        raise SystemExit(download(args.layer, args.dest))
    raise SystemExit(verify(args.dest))
