"""Tests for train CLI helper functions."""

from pathlib import Path

from ellora.cli.train import _find_latest_checkpoint_dir


def test_find_latest_checkpoint_dir_returns_highest_step(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-10").mkdir()
    (tmp_path / "checkpoint-200").mkdir()
    (tmp_path / "misc").mkdir()

    latest = _find_latest_checkpoint_dir(tmp_path)
    assert latest is not None
    assert latest.name == "checkpoint-200"


def test_find_latest_checkpoint_dir_returns_none_when_empty(tmp_path: Path) -> None:
    assert _find_latest_checkpoint_dir(tmp_path) is None
