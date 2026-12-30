"""Deterministic execution and verification guards for PC-1619 scripts."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def enforce_unoptimized() -> None:
    """Refuse Python optimization modes (-O / PYTHONOPTIMIZE) with exit code 2."""
    opt_env = os.environ.get("PYTHONOPTIMIZE", "").strip()
    if (not __debug__) or (opt_env not in ("", "0")):
        sys.stderr.write(
            "ERROR: Refusing to run under Python optimization "
            f"(-O / PYTHONOPTIMIZE={opt_env!r}).\n"
        )
        raise SystemExit(2)


def require(cond: bool, msg: str) -> None:
    """Always-on check (independent of Python assert stripping)."""
    if not cond:
        raise AssertionError(msg)


def write_json(path: Path, payload: dict) -> None:
    """Write deterministic canonical JSON with trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def arb_to_str(x, digits: int = 30) -> str:
    """Format a python-flint arb midpoint as a clean decimal string."""
    return x.mid().str(digits, radius=False)


def arb_rad_le(x, tol_str: str) -> bool:
    """Strictly verify |x| <= tol in Arb interval arithmetic."""
    import flint
    tol = flint.arb(tol_str)
    return bool(abs(x) <= tol)
