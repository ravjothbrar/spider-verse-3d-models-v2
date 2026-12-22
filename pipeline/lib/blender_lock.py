"""Concurrency limiter and helper for running headless Blender processes.

Uses fcntl.flock across two lockfiles (/tmp/blender_slot_0.lock and
/tmp/blender_slot_1.lock) so at most two Blender instances run simultaneously
on the VM, each capped to --threads 2 by default.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import subprocess
import time
from pathlib import Path
from typing import Iterator, Mapping, Sequence

LOCK_PATHS = (
    Path("/tmp/blender_slot_0.lock"),
    Path("/tmp/blender_slot_1.lock"),
)


@contextlib.contextmanager
def blender_slot(
    poll_interval: float = 0.25,
    timeout: float | None = None,
) -> Iterator[int]:
    """Acquire one of the two global Blender execution slots.

    Yields the acquired slot index (0 or 1). Blocks until a slot becomes free
    or raises TimeoutError if ``timeout`` seconds elapse.
    """
    start = time.monotonic()
    fd = None
    slot_idx = -1

    while fd is None:
        for idx, lock_path in enumerate(LOCK_PATHS):
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            candidate_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
            try:
                fcntl.flock(candidate_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.ftruncate(candidate_fd, 0)
                os.write(candidate_fd, f"{os.getpid()}\n".encode("ascii"))
                fd = candidate_fd
                slot_idx = idx
                break
            except BlockingIOError:
                os.close(candidate_fd)
            except Exception:
                os.close(candidate_fd)
                raise

        if fd is None:
            if timeout is not None and (time.monotonic() - start) >= timeout:
                raise TimeoutError(
                    f"Timed out after {timeout:.1f}s waiting for a Blender lock slot"
                )
            time.sleep(poll_interval)

    try:
        yield slot_idx
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def run_blender(
    script_path: str | os.PathLike[str],
    args: Sequence[str | os.PathLike[str]] = (),
    env: Mapping[str, str] | None = None,
    threads: int = 2,
    check: bool = True,
    capture_output: bool = False,
    timeout: float | None = None,
    blender_bin: str = "blender",
) -> subprocess.CompletedProcess[str]:
    """Execute a Python script inside headless Blender under a lock slot.

    Always runs with ``--background --factory-startup --threads <threads>
    --python-exit-code 1`` so scripts are reproducible and Python failures
    propagate as non-zero exit codes.
    """
    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--threads",
        str(int(threads)),
        "--python-exit-code",
        "1",
        "--python",
        str(script_path),
        "--",
        *[str(a) for a in args],
    ]

    merged_env = os.environ.copy()
    merged_env.setdefault("OMP_NUM_THREADS", str(int(threads)))
    merged_env.setdefault("OPENBLAS_NUM_THREADS", "1")
    merged_env.setdefault("MKL_NUM_THREADS", "1")
    if env:
        merged_env.update({k: str(v) for k, v in env.items()})

    with blender_slot(timeout=timeout):
        return subprocess.run(
            cmd,
            env=merged_env,
            check=check,
            capture_output=capture_output,
            text=True,
            timeout=timeout,
        )
