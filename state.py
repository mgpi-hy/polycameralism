"""
Where Poly keeps its persistent state (narrative memory, habits).

Defaults to the repo directory. Set POLY_STATE_DIR to keep separate minds
(or to run tests without touching the real one).

Writes are atomic: a crash mid-save leaves the previous file intact instead
of a half-written JSON that would make the next launch fail.
"""

import json
import os
import shutil
from datetime import datetime

_DEFAULT_DIR = os.path.dirname(os.path.abspath(__file__))


def state_dir():
    path = os.environ.get("POLY_STATE_DIR", _DEFAULT_DIR)
    os.makedirs(path, exist_ok=True)
    return path


def state_path(name):
    """Resolved lazily so POLY_STATE_DIR can change between calls (tests)."""
    return _LazyPath(name)


class _LazyPath(os.PathLike):
    def __init__(self, name):
        self.name = name

    def __fspath__(self):
        return os.path.join(state_dir(), self.name)

    def __str__(self):
        return self.__fspath__()

    def __repr__(self):
        return f"<state {self.__fspath__()}>"


def read_json(path, default_factory):
    path = os.fspath(path)
    if not os.path.exists(path):
        return default_factory()
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError):
        # keep the broken file for inspection, start fresh
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        shutil.move(path, f"{path}.corrupt-{stamp}")
        return default_factory()


def write_json_atomic(path, data):
    path = os.fspath(path)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def remove(path):
    path = os.fspath(path)
    if os.path.exists(path):
        os.remove(path)
