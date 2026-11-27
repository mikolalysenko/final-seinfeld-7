"""Run a continuous performance across the disc's editorial cuts."""

from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
import sys


@contextmanager
def study_path():
    studies = Path(__file__).resolve().parents[2] / "studies" / "ENDING2E"
    sys.path.insert(0, str(studies))
    try:
        yield
    finally:
        sys.path.remove(str(studies))


def stage(c, name, first, last):
    # Shared grips, costume attachments and lighting use performance time.
    bounds = c.first, c.last
    with study_path():
        try:
            c.first, c.last = first, last
            return import_module(name).build(c)
        finally:
            c.first, c.last = bounds


def band(ff7, frame):
    import numpy as np

    overlay = np.zeros((224, 320, 4), np.float32)
    overlay[168:, :, 3] = 1
    return overlay
