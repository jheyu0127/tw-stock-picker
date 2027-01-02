"""Bootstrap sys.path and shared repository paths for scripts under research/."""
from __future__ import annotations

import sys
from pathlib import Path

RESEARCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = RESEARCH_DIR.parent
REPORTS_DIR = REPO_ROOT / "reports"
CACHE_DIR = REPO_ROOT / "backtest_cache"


def ensure_repo_paths() -> Path:
    """Ensure both repository root and research/ are importable on sys.path."""
    for target in (str(REPO_ROOT), str(RESEARCH_DIR)):
        if target not in sys.path:
            sys.path.insert(0, target)
    return REPO_ROOT


ensure_repo_paths()
