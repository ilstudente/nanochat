"""
Test checkpoint resolution in the checkpoint manager.

python -m pytest tests/test_checkpoint.py -v
"""

import os

import pytest
from nanochat.checkpoint_manager import find_last_step


def touch(path, mtime=None):
    with open(path, "w") as f:
        f.write("x")
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def test_find_last_step_picks_newest_file(tmp_path):
    # Two runs saved into the same directory: the newer run stopped at a lower step.
    touch(tmp_path / "model_000047.pt", mtime=1000)
    touch(tmp_path / "model_000043.pt", mtime=2000)
    touch(tmp_path / "optim_000047_rank0.pt", mtime=3000)  # non-model files are ignored
    assert find_last_step(tmp_path) == 43


def test_find_last_step_single_run(tmp_path):
    # Within a single run, later steps are written later, so the highest step wins.
    touch(tmp_path / "model_000100.pt", mtime=1000)
    touch(tmp_path / "model_000200.pt", mtime=2000)
    assert find_last_step(tmp_path) == 200


def test_find_last_step_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_last_step(tmp_path)
