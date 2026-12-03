import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
import fcntl

import torch


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def save_json(path, value):
    atomic(path, lambda stream: stream.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode()))


def save_tensor(path, value):
    atomic(path, lambda stream: torch.save(value, stream))


@contextmanager
def lock(path, *, wait=True):
    # Keep the inode across releases so simultaneous callers lock the same file.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def job_active(job):
    if not job or job == os.environ.get("SLURM_JOB_ID"):
        return False
    status = subprocess.run(
        ["squeue", "--noheader", "--user", os.environ["USER"], "--format=%A"],
        capture_output=True, check=True, text=True,
    )
    return job in status.stdout.split()
