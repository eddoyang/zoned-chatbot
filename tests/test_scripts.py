import tomllib
from pathlib import Path

import pytest

from zoned_chatbot import scripts
from zoned_chatbot.pipelines.ingest import Result
from zoned_chatbot.scripts import summarize
from zoned_chatbot.web.library import Upload, Uploads

ROOT = Path(__file__).resolve().parents[1]


def test_summary_exits_with_an_error_only_when_something_failed(capsys):
    summarize([Result("a.pdf", "ingested"), Result("b.pdf", "skipped")])
    assert "ingested 1" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        summarize([Result("a.pdf", "ingested"), Result("b.pdf", "failed")])
    assert exc.value.code == 1


def test_every_command_exists():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    for target in project["scripts"].values():
        module, name = target.split(":")
        assert module == scripts.__name__
        assert callable(getattr(scripts, name))


def test_app_can_start_the_upload_reader(monkeypatch, tmp_path):
    # Nothing listens on port 1, so the reader starts and then reports the database
    monkeypatch.setenv("DATABASE_URL", "postgresql://ci:ci@127.0.0.1:1/ci")
    message = Uploads()._read(Upload(1, 2, tmp_path / "missing.pdf"))
    assert "database" in message.lower()
