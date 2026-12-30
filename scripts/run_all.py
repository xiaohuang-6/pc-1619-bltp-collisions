"""Master deterministic runner for PC-1619: builds C++17 verifier, runs T1-T5,
dynamic literature audit, tamper tests, and generates data/manifest.json.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _guard import REPO_ROOT, enforce_unoptimized, require, sha256_file, write_json

enforce_unoptimized()


def run_step(cmd: list[str], stdout_path: Path | None = None, cwd: Path = REPO_ROOT) -> None:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", LC_ALL="C")
    if stdout_path is not None:
        with stdout_path.open("w", encoding="utf-8") as f:
            p = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.PIPE, text=True)
    else:
        p = subprocess.run(cmd, cwd=cwd, env=env, text=True)
    if p.returncode != 0:
        err = p.stderr if stdout_path is not None else ""
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n{err}")


def build_manifest() -> dict:
    files = []
    skip_names = {"manifest.json", "bltp_check"}
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.name in skip_names or path.suffix in (".pyc", ".pyo", ".o"):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        files.append({
            "path": rel,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return {
        "problem": "PC-1619",
        "file_count": len(files),
        "files": files,
    }


def main() -> None:
    skip_cpp = os.environ.get("PC1619_SKIP_CPP_BUILD", "") == "1"
    if not skip_cpp:
        run_step(["make", "clean"])
        run_step(["make", "all"])
        run_step([str(REPO_ROOT / "cpp" / "bltp_check")], stdout_path=REPO_ROOT / "data" / "cpp_results.json")
    else:
        require((REPO_ROOT / "data" / "cpp_results.json").is_file(), "data/cpp_results.json missing")

    py = [sys.executable, "-B"]
    for script in [
        "prove_theorem_1.py",
        "prove_theorem_2.py",
        "prove_theorem_3.py",
        "prove_theorem_4.py",
        "prove_theorem_5.py",
        "audit_literature.py",
        "tamper_tests.py",
    ]:
        run_step(py + [str(REPO_ROOT / "scripts" / script)])

    manifest = build_manifest()
    write_json(REPO_ROOT / "data" / "manifest.json", manifest)
    print(f"PASS run_all: manifest.json written ({manifest['file_count']} files)")


if __name__ == "__main__":
    main()
