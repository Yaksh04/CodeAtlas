"""Is the stored index of a commit identical to one built from scratch? Exit status 1 if not.

Usage:
    python scripts/check_index.py <repo> --rev <sha> --home <data dir> --scratch <empty dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from codeatlas.index.incremental import index_differences
from codeatlas.index.pipeline import DB_NAME, build_index, index_path
from codeatlas.ingest.chunker import get_chunker
from codeatlas.ingest.repo import resolve_repository


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("--rev", required=True)
    parser.add_argument("--home", type=Path, required=True, help="holds the index to check")
    parser.add_argument("--scratch", type=Path, required=True, help="for the fresh build")
    args = parser.parse_args()

    chunker = get_chunker("ast")
    repo = resolve_repository(args.repo, args.rev, args.home)
    stored = index_path(repo, chunker, args.home) / DB_NAME
    if not stored.exists():
        print(f"no index of {repo.indexed_commit[:12]} under {args.home}")
        return 1
    build_index(repo, chunker, args.scratch)
    different = index_differences(stored, index_path(repo, chunker, args.scratch) / DB_NAME)
    print(f"differs in: {', '.join(different)}" if different else "identical to a fresh build")
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
