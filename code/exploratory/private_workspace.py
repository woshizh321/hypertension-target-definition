"""Locate the authorized local archives and expected input identities."""

from functools import lru_cache
import json
import os
from pathlib import Path
import re


def _configured_path(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set {name} to an authorized local path. See PHASEIII_REPRODUCIBILITY.md.")
    return Path(value).expanduser().resolve(strict=True)


@lru_cache(maxsize=1)
def workspace():
    """Return the private workspace containing analysis/, adjudication/ and PHASEIII/."""
    path = _configured_path("LABELBIAS_RESEARCH_ROOT")
    if not path.is_dir():
        raise ValueError("LABELBIAS_RESEARCH_ROOT must be a directory")
    return path


@lru_cache(maxsize=1)
def _authority():
    path = _configured_path("LABELBIAS_EXPLORATORY_AUTHORITY")
    return json.loads(path.read_text(encoding="utf-8"))["files"]


def expected_sha256(path):
    """Read the expected fingerprint from the trusted private authority, never from the input."""
    relative_path = path.relative_to(workspace()).as_posix()
    digest = _authority().get(relative_path)
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"Missing or invalid trusted digest for {relative_path}")
    return digest
