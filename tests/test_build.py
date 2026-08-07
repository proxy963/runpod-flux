"""Build-definition consistency: drift the image build cannot notice itself."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
REQUIREMENTS = (ROOT / "requirements.txt").read_text(encoding="utf-8")


def test_downloader_pins_match_requirements():
    """The downloader stage duplicates two pins on purpose: installing from
    requirements.txt there would put every requirements edit upstream of the
    34 GB download. This test is what keeps the two copies from drifting."""
    for package in ("huggingface_hub", "hf-xet"):
        wanted = re.search(rf"^{re.escape(package)}==([\w.]+)", REQUIREMENTS, re.M)
        baked = re.search(rf"pip install [^\n]*{re.escape(package)}==([\w.]+)", DOCKERFILE)
        assert wanted, f"{package} not pinned in requirements.txt"
        assert baked, f"{package} not pinned in the Dockerfile downloader stage"
        assert wanted.group(1) == baked.group(1), (
            f"{package} is {baked.group(1)} in the Dockerfile but {wanted.group(1)} "
            "in requirements.txt; the downloader would fetch with a different "
            "hub version than the runtime uses."
        )


def test_build_id_arg_is_wired():
    """worker.build in every response comes from this chain; if it breaks, every
    deploy verification silently reports 'dev'."""
    assert "ARG BUILD_ID" in DOCKERFILE
    assert "ENV BUILD_ID=${BUILD_ID}" in DOCKERFILE
