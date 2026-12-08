"""Build a Zenodo-ready reproducibility release archive with SHA256SUMS.

Bundles source code, tests, docs, CITATION.cff, frozen ANALYSIS_PLAN.md,
and all empirical JSON/CSV outputs under data/empirical_results/ (excluding .env,
.venv, caches, and binary index caches).

Usage:
    PYTHONPATH=src python scripts/build_release_artifact.py \
      --out-zip data/positionscope_zenodo_artifact.zip
"""

from __future__ import annotations

import argparse
import hashlib
import os
import zipfile
from pathlib import Path

_EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "htmlcov",
    "dist",
    "build",
}
_EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".pkl", ".db-wal", ".db-shm"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_release_archive(repo_root: Path, out_zip: Path, *, include_results: bool = True) -> int:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    checksum_lines: list[str] = []
    count = 0

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(repo_root):
            rel_root = Path(root).relative_to(repo_root)
            dirs[:] = [
                d
                for d in sorted(dirs)
                if d not in _EXCLUDE_DIRS
                and not d.endswith(".egg-info")
                and (include_results or str((rel_root / d).as_posix()) != "data/empirical_results")
                and str((rel_root / d).as_posix()) != "storage/indexes"
            ]
            for fname in sorted(files):
                fpath = Path(root) / fname
                if fpath.resolve() == out_zip.resolve():
                    continue
                if fname in (".env", ".coverage") or fpath.suffix.lower() in _EXCLUDE_SUFFIXES:
                    continue
                if fpath.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
                    continue
                rel = fpath.relative_to(repo_root).as_posix()
                zf.write(fpath, f"positionscope-ai-artifact/{rel}")
                checksum_lines.append(f"{_sha256_file(fpath)}  {rel}")
                count += 1

        zf.writestr("positionscope-ai-artifact/SHA256SUMS.txt", "\n".join(checksum_lines) + "\n")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Zenodo reproducibility release artifact zip")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--out-zip", type=str, default="data/positionscope_zenodo_artifact.zip")
    parser.add_argument("--no-results", action="store_true")
    args = parser.parse_args()

    n_files = build_release_archive(
        Path(args.repo_root).resolve(),
        Path(args.out_zip).resolve(),
        include_results=not args.no_results,
    )
    print(f"Built {args.out_zip} with {n_files} files + SHA256SUMS.txt")


if __name__ == "__main__":
    main()
