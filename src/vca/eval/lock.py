"""One process per run directory: runner and grader both write preds.json / grade.json there."""

import os
from contextlib import contextmanager
from pathlib import Path

LOCK_NAME = ".vca.lock"


@contextmanager
def run_dir_lock(run_dir: Path):
    """Hold an exclusive lock file for the whole read-modify-write of a run directory.

    Two runners with different configs, or two graders on different batches, would otherwise
    both read the same old preds.json / grade.json and overwrite each other.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / LOCK_NAME
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(
            f"{run_dir} is in use by another process (lock {path}). "
            "If no other run is active, delete the lock file and retry."
        ) from None
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        path.unlink(missing_ok=True)
