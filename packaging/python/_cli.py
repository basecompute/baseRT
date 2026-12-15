"""The `basert` command installed by `pip install basert`.

Copied into the wheel as baseRT/_cli.py by packaging/python/build-wheel.sh.
It replaces this process with the `basert` launcher bundled in _engine/ rather
than running it as a child, so signals, exit codes and the terminal pass
straight through, and the launcher sees its real path and finds the `basert-*`
runtime tools and kernel files sitting beside it.

Windows has no exec: os.execv there starts a new process and ends this one at
once, so the console prompt returns while basert still runs and its exit code
is lost. There the launcher (basert.exe) runs as a child in the same console,
this process ignores the Ctrl-C the console sends to both (basert decides what
it means), and exits with basert's code.
"""

import os
import sys
from pathlib import Path


def main() -> None:
    windows = os.name == "nt"
    exe = Path(__file__).resolve().parent / "_engine" / ("basert.exe" if windows else "basert")
    if not (exe.is_file() if windows else os.access(exe, os.X_OK)):
        sys.exit(
            f"basert: the bundled launcher is missing or not executable ({exe}). "
            "Reinstall with `pip install --force-reinstall basert`."
        )
    if windows:
        import signal
        import subprocess

        signal.signal(signal.SIGINT, signal.SIG_IGN)
        sys.exit(subprocess.call([str(exe), *sys.argv[1:]]))
    os.execv(exe, [str(exe), *sys.argv[1:]])
