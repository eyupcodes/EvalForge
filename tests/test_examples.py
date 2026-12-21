"""The bundled example files must keep working as the README describes."""

import json
from pathlib import Path

from typer.testing import CliRunner

from evalforge.cli import app

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
runner = CliRunner()


def test_example_quickstart_runs_end_to_end(tmp_path):
    verdicts = tmp_path / "verdicts.jsonl"

    run = runner.invoke(
        app,
        [
            "run",
            str(EXAMPLES / "cases.jsonl"),
            "--judge",
            "token_f1",
            "--threshold",
            "0.3",
            "-o",
            str(verdicts),
        ],
    )
    assert run.exit_code == 0, run.output
    assert "4/10 passed (token_f1)" in run.output

    report = runner.invoke(
        app,
        [
            "agreement",
            str(verdicts),
            str(EXAMPLES / "labels.jsonl"),
            "--json",
            "--show-disagreements",
        ],
    )
    assert report.exit_code == 0, report.output
    data = json.loads(report.stdout)
    assert data["n"] == 10
    assert data["confusion"] == {"tp": 4, "fp": 0, "fn": 4, "tn": 2}
    assert data["precision"] == 1.0
    assert data["recall"] == 0.5
    assert data["specificity"] == 1.0
    assert [d["case_id"] for d in data["disagreements"]] == ["q10", "q2", "q6", "q9"]
