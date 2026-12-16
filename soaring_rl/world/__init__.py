"""Batched, realistic cross-country soaring on real forecast days."""

import hashlib
from pathlib import Path

import numba

# Compiled functions call each other across files, but numba only notices changes in a function's own
# file. Keying the cache on all the sources keeps old physics from being reused after an edit.
_here = Path(__file__).resolve()
_sources = b"".join(p.read_bytes() for p in sorted(_here.parent.glob("*.py")))
_cache = _here.parents[2] / "experiments/results/world/numba" / hashlib.sha1(_sources).hexdigest()[:12]
try:
    _cache.mkdir(parents=True, exist_ok=True)
    numba.config.CACHE_DIR = str(_cache)
except OSError:
    pass
