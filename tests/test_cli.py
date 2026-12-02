import subprocess
import sys

import pytest

import codec
from codec import config
from codec.cli import main


def test_package_exposes_version():
    assert codec.__version__ == "0.1.0"


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "codec" in capsys.readouterr().out


def test_module_entry_point_runs():
    completed = subprocess.run(
        [sys.executable, "-m", "codec", "--help"], capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr


def test_data_dir_defaults_outside_repo(monkeypatch):
    monkeypatch.delenv("CODEC_DATA", raising=False)
    assert config.data_dir() == config.DEFAULT_DATA_DIR
    assert config.REPO_ROOT not in config.data_dir().parents


def test_data_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEC_DATA", str(tmp_path))
    assert config.data_dir() == tmp_path
    assert config.videomme_dir() == tmp_path / "videomme"


def test_repo_root_contains_pyproject():
    assert (config.REPO_ROOT / "pyproject.toml").exists()


def test_synthetic_clips_are_generated(clips):
    for path in (clips.cut, clips.text, clips.moving_box, clips.tone):
        assert path.stat().st_size > 0
