"""Build or run the web page without putting ``node_modules`` inside the checkout.

On this team's machines the checkout is in OneDrive, which should not sync tens of thousands of
package files. This copies ``web/`` to the data directory, runs npm there, and copies back only
``package-lock.json``. Elsewhere, plain ``npm install && npm run build`` inside ``web/`` works.

Usage:
    python scripts/web.py install    # npm install (or `npm ci` when there is a lock file)
    python scripts/web.py test       # type check and unit tests
    python scripts/web.py build      # -> <data dir>/web-dist, which `codeatlas serve` serves
    python scripts/web.py dev        # live-reloading page on port 3000 (run `codeatlas serve` too)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from codeatlas.core.paths import data_home

SOURCE = Path(__file__).resolve().parent.parent / "web"
GENERATED = {"node_modules", ".next", "out", "monaco", "next-env.d.ts", "tsconfig.tsbuildinfo"}


def source_files() -> list[Path]:
    return [
        path
        for path in SOURCE.rglob("*")
        if path.is_file() and not GENERATED.intersection(path.relative_to(SOURCE).parts)
    ]


def sync(work: Path, seen: dict[Path, float]) -> None:
    """Copy new and changed source files; delete those removed since the last call."""
    current = {path.relative_to(SOURCE): path.stat().st_mtime for path in source_files()}
    for relative, modified in current.items():
        if seen.get(relative) != modified:
            target = work / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / relative, target)
    for relative in set(seen) - set(current):
        (work / relative).unlink(missing_ok=True)
    seen.clear()
    seen.update(current)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["install", "test", "build", "dev"])
    args = parser.parse_args()
    npm = shutil.which("npm")
    if npm is None:
        print("npm was not found: install Node.js 24 or newer", file=sys.stderr)
        return 2

    work = data_home() / "web-work"
    # start from the checkout: drop sources that were removed since the last run
    if work.exists():
        for child in work.iterdir():
            if child.name not in {"node_modules", ".next"}:
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    work.mkdir(parents=True, exist_ok=True)
    seen: dict[Path, float] = {}
    sync(work, seen)

    environment = {**os.environ, "NEXT_TELEMETRY_DISABLED": "1"}

    def run(*command: str) -> int:
        done = subprocess.run([npm, *command], cwd=work, env=environment, check=False)
        return done.returncode

    if args.command == "install":
        code = run("ci" if (work / "package-lock.json").exists() else "install")
        if code == 0:
            shutil.copyfile(work / "package-lock.json", SOURCE / "package-lock.json")
        return code
    if not (work / "node_modules").is_dir():
        print("run `python scripts/web.py install` first", file=sys.stderr)
        return 2
    if args.command == "test":
        return run("run", "test") or run("run", "typecheck")
    if args.command == "build":
        code = run("run", "build")
        if code == 0:
            target = data_home() / "web-dist"
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(work / "out", target)
            print(f"built into {target}")
        return code

    def watch() -> None:
        while True:
            time.sleep(1)
            sync(work, seen)

    threading.Thread(target=watch, daemon=True).start()
    try:
        return run("run", "dev")
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
