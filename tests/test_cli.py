import json
import time

import httpx
import pytest
from typer.testing import CliRunner

from evalforge import __version__
from evalforge.cli import app
from evalforge.judges.llm import OpenAICompatibleClient

runner = CliRunner()

CASES = [
    {"id": "q1", "input": "?", "output": "Victor Hugo", "reference": "Victor Hugo"},
    {"id": "q2", "input": "?", "output": "Balzac", "reference": "Victor Hugo"},
]


@pytest.fixture
def cases_file(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(c) for c in CASES) + "\n", encoding="utf-8")
    return path


def test_run_writes_verdicts_to_file(cases_file, tmp_path):
    out = tmp_path / "verdicts.jsonl"
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "exact_match", "-o", str(out)]
    )
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["case_id"], r["passed"]) for r in rows] == [("q1", True), ("q2", False)]
    assert "1/2 passed (exact_match)" in result.output


def test_run_prints_jsonl_to_stdout(cases_file):
    result = runner.invoke(app, ["run", str(cases_file), "--judge", "token_f1"])
    assert result.exit_code == 0, result.output
    first = json.loads(result.stdout.splitlines()[0])
    assert first["judge"] == "token_f1"
    assert first["score"] == 1.0


def test_run_threshold_changes_outcome(cases_file):
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "token_f1", "--threshold", "0"]
    )
    assert result.exit_code == 0
    assert "2/2 passed" in result.output


def test_min_pass_rate_passes_when_met_and_still_writes_verdicts(cases_file, tmp_path):
    out = tmp_path / "verdicts.jsonl"
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "exact_match", "-o", str(out)]
        + ["--min-pass-rate", "0.5"],
    )
    assert result.exit_code == 0, result.output
    assert len(out.read_text().splitlines()) == 2


def test_min_pass_rate_fails_when_below_threshold(cases_file, tmp_path):
    out = tmp_path / "verdicts.jsonl"
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "exact_match", "-o", str(out)]
        + ["--min-pass-rate", "0.9"],
    )
    assert result.exit_code == 1
    assert "1/2 passed" in result.output
    assert "pass rate 0.500 is below --min-pass-rate 0.9" in result.output
    assert len(out.read_text().splitlines()) == 2


def test_min_pass_rate_rejects_out_of_range_value(cases_file):
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "exact_match", "--min-pass-rate", "2"]
    )
    assert result.exit_code == 2


def test_run_contains_all_with_phrases(cases_file):
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "contains_all", "--phrase", "hugo"],
    )
    assert result.exit_code == 0
    assert "1/2 passed (contains_all)" in result.output


def test_run_regex_with_pattern(cases_file):
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "regex", "--pattern", "^balzac$"]
    )
    assert result.exit_code == 0
    assert "1/2 passed (regex)" in result.output


def test_run_regex_ignores_case_by_default(cases_file):
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "regex", "--pattern", "^[a-z ]+$"]
    )
    assert result.exit_code == 0
    assert "2/2 passed (regex)" in result.output


def test_run_regex_case_sensitive(cases_file):
    result = runner.invoke(
        app,
        [
            "run",
            str(cases_file),
            "--judge",
            "regex",
            "--pattern",
            "^[a-z ]+$",
            "--case-sensitive",
        ],
    )
    assert result.exit_code == 0
    assert "0/2 passed (regex)" in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--judge", "contains_all"], "needs at least one --phrase"),
        (["--judge", "contains_all", "--phrase", "?!"], "after normalization"),
        (["--judge", "regex"], "needs --pattern"),
        (["--judge", "regex", "--pattern", "("], "invalid --pattern"),
    ],
)
def test_run_rejects_bad_judge_options(cases_file, args, message):
    result = runner.invoke(app, ["run", str(cases_file), *args])
    assert result.exit_code == 1
    assert message in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--judge", "regex", "--pattern", "a", "--threshold", "0.8"], "--threshold"),
        (["--judge", "exact_match", "--threshold", "0.5"], "--threshold"),
        (["--judge", "exact_match", "--phrase", "hugo"], "--phrase"),
        (["--judge", "token_f1", "--pattern", "^a"], "--pattern"),
        (["--judge", "token_f1", "--rubric", "r"], "--rubric"),
        (["--judge", "regex", "--pattern", "a", "--model", "m"], "--model"),
        (["--judge", "exact_match", "--case-sensitive"], "--case-sensitive"),
        (["--judge", "token_f1", "--case-sensitive"], "--case-sensitive"),
        (["--judge", "exact_match", "--base-url", "http://x/v1"], "--base-url"),
        (["--judge", "regex", "--pattern", "a", "--api-key-env", "K"], "--api-key-env"),
    ],
)
def test_run_rejects_options_the_judge_does_not_use(cases_file, args, message):
    result = runner.invoke(app, ["run", str(cases_file), *args])
    assert result.exit_code == 1
    assert f"{message} does not apply to --judge" in result.output
    assert "passed" not in result.output


def test_run_accepts_options_that_apply_to_the_judge(cases_file):
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "contains_all", "--phrase", "hugo"]
        + ["--threshold", "0.5"],
    )
    assert result.exit_code == 0, result.output


def test_run_reports_missing_reference_without_traceback(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"id": "a", "input": "q", "output": "x"}\n')
    result = runner.invoke(app, ["run", str(path), "--judge", "exact_match"])
    assert result.exit_code == 1
    assert "needs a reference answer" in result.output


def test_run_reports_bad_input_file(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text("not json\n")
    result = runner.invoke(app, ["run", str(path), "--judge", "exact_match"])
    assert result.exit_code == 1
    assert "c.jsonl:1: invalid JSON" in result.output


def test_run_and_agreement_preserve_unicode_line_separators(tmp_path):
    case_id = f"q{chr(0x2028)}1"
    answer = f"first{chr(0x2029)}second"
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps(
            {"id": case_id, "input": "?", "output": answer, "reference": answer},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    verdicts = tmp_path / "verdicts.jsonl"
    run = runner.invoke(
        app, ["run", str(cases), "--judge", "exact_match", "-o", str(verdicts)]
    )
    assert run.exit_code == 0, run.output
    assert json.loads(verdicts.read_text(encoding="utf-8"))["case_id"] == case_id

    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        json.dumps({"case_id": case_id, "human_pass": True}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report = runner.invoke(app, ["agreement", str(verdicts), str(labels), "--json"])
    assert report.exit_code == 0, report.output
    assert json.loads(report.stdout)["accuracy"] == 1.0


def test_run_reports_unwritable_output(cases_file, tmp_path):
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "exact_match", "-o", str(tmp_path)],
    )
    assert result.exit_code == 1
    assert result.output.startswith("error:")


def write_labels(tmp_path, labels):
    path = tmp_path / "labels.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"case_id": k, "human_pass": v}) for k, v in labels.items()
        )
        + "\n"
    )
    return path


def make_verdicts(cases_file, tmp_path):
    out = tmp_path / "verdicts.jsonl"
    runner.invoke(
        app, ["run", str(cases_file), "--judge", "exact_match", "-o", str(out)]
    )
    return out


def test_agreement_prints_report(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": True, "q2": False})
    result = runner.invoke(app, ["agreement", str(verdicts), str(labels)])
    assert result.exit_code == 0, result.output
    assert "accuracy: 1.000" in result.output
    assert "kappa:    1.000" in result.output
    assert "precision: 1.000" in result.output
    assert "recall:    1.000" in result.output
    assert "f1:        1.000" in result.output
    assert "specificity: 1.000" in result.output
    assert "tp=1 fp=0 fn=0 tn=1" in result.output


def test_agreement_reports_undefined_kappa(cases_file, tmp_path):
    verdicts = tmp_path / "v.jsonl"
    verdicts.write_text('{"case_id": "a", "judge": "j", "score": 1, "passed": true}\n')
    labels = write_labels(tmp_path, {"a": True})
    result = runner.invoke(app, ["agreement", str(verdicts), str(labels)])
    assert result.exit_code == 0
    assert "kappa:    undefined" in result.output


def test_agreement_reports_mismatched_ids(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": True})
    result = runner.invoke(app, ["agreement", str(verdicts), str(labels)])
    assert result.exit_code == 1
    assert "differ" in result.output


def test_agreement_mismatch_error_is_bounded(tmp_path):
    verdicts = tmp_path / "v.jsonl"
    verdicts.write_text(
        "".join(
            f'{{"case_id": "v{i}", "judge": "j", "score": 1, "passed": true}}\n'
            for i in range(100)
        )
    )
    labels = write_labels(tmp_path, {f"l{i}": True for i in range(100)})
    result = runner.invoke(app, ["agreement", str(verdicts), str(labels)])
    assert result.exit_code == 1
    assert "100 without a label" in result.output
    assert "... and 95 more" in result.output
    assert "'v99'" not in result.output


def test_agreement_reports_missing_file(tmp_path):
    result = runner.invoke(
        app, ["agreement", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]
    )
    assert result.exit_code == 1
    assert "cannot read" in result.output


def test_agreement_json_output(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": True, "q2": False})
    result = runner.invoke(app, ["agreement", str(verdicts), str(labels), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["n"] == 2
    assert report["accuracy"] == 1.0
    assert report["kappa"] == 1.0
    assert report["confusion"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}


def test_agreement_json_reports_null_kappa(tmp_path):
    verdicts = tmp_path / "v.jsonl"
    verdicts.write_text('{"case_id": "a", "judge": "j", "score": 1, "passed": true}\n')
    labels = write_labels(tmp_path, {"a": True})
    result = runner.invoke(app, ["agreement", str(verdicts), str(labels), "--json"])
    assert result.exit_code == 0
    assert json.loads(result.output)["kappa"] is None


def test_min_kappa_passes_when_met(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": True, "q2": False})
    result = runner.invoke(
        app, ["agreement", str(verdicts), str(labels), "--min-kappa", "0.6"]
    )
    assert result.exit_code == 0, result.output
    assert "kappa:    1.000" in result.output


def test_min_kappa_fails_when_below_threshold(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": False, "q2": True})
    result = runner.invoke(
        app, ["agreement", str(verdicts), str(labels), "--min-kappa", "0.6"]
    )
    assert result.exit_code == 1
    assert "kappa:    -1.000" in result.output
    assert "below --min-kappa 0.6" in result.output


def test_min_kappa_fails_when_undefined(tmp_path):
    verdicts = tmp_path / "v.jsonl"
    verdicts.write_text('{"case_id": "a", "judge": "j", "score": 1, "passed": true}\n')
    labels = write_labels(tmp_path, {"a": True})
    result = runner.invoke(
        app, ["agreement", str(verdicts), str(labels), "--json", "--min-kappa", "0.1"]
    )
    assert result.exit_code == 1
    assert "undefined" in result.output


class FakeJudgeClient:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)

    def complete(self, system: str, user: str) -> str:
        return self.replies.pop(0)


@pytest.fixture
def fake_llm(monkeypatch):
    def install(*replies: str) -> list[tuple[str, str, str]]:
        built: list[tuple[str, str, str]] = []

        def factory(model: str, base_url: str, api_key_env: str):
            built.append((model, base_url, api_key_env))
            return FakeJudgeClient(*replies)

        monkeypatch.setattr("evalforge.cli.build_llm_client", factory)
        return built

    return install


def test_run_llm_judge_writes_verdicts_agreement_can_read(
    cases_file, tmp_path, fake_llm
):
    built = fake_llm('{"score": 1, "reason": "ok"}', '{"score": 0.1, "reason": "no"}')
    out = tmp_path / "verdicts.jsonl"
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        '{"case_id": "q1", "human_pass": true}\n'
        '{"case_id": "q2", "human_pass": false}\n',
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        [
            *["run", str(cases_file), "--judge", "llm", "-o", str(out)],
            *["--rubric", "Is it right?", "--model", "judge-1"],
            *["--base-url", "http://localhost:8000/v1", "--api-key-env", "MY_KEY"],
        ],
    )
    assert result.exit_code == 0, result.output
    assert built == [("judge-1", "http://localhost:8000/v1", "MY_KEY")]
    assert "1/2 passed (llm_judge)" in result.output

    report = runner.invoke(app, ["agreement", str(out), str(labels), "--json"])
    assert report.exit_code == 0, report.output
    assert json.loads(report.stdout)["accuracy"] == 1.0


def test_run_llm_judge_threshold(cases_file, fake_llm):
    fake_llm('{"score": 0.6}', '{"score": 0.6}')
    result = runner.invoke(
        app,
        [
            *["run", str(cases_file), "--judge", "llm", "--rubric", "r"],
            *["--model", "m", "--threshold", "0.7"],
        ],
    )
    assert result.exit_code == 0, result.output
    assert "0/2 passed" in result.output


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--model", "m"], "--rubric"),
        (["--rubric", "r"], "--model"),
    ],
)
def test_run_llm_judge_requires_rubric_and_model(cases_file, extra, message):
    result = runner.invoke(app, ["run", str(cases_file), "--judge", "llm", *extra])
    assert result.exit_code == 1
    assert message in result.output


def test_run_llm_judge_reports_unparseable_reply(cases_file, fake_llm):
    fake_llm("not json", "still not json")
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "llm", "--rubric", "r", "--model", "m"],
    )
    assert result.exit_code == 1
    assert "error:" in result.output
    assert "q1" in result.output


def test_run_keeps_verdicts_judged_before_a_failure(cases_file, tmp_path, fake_llm):
    fake_llm('{"score": 1, "reason": "ok"}', "not json", "still not json")
    out = tmp_path / "verdicts.jsonl"
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "llm", "--rubric", "r", "--model", "m"]
        + ["-o", str(out)],
    )
    assert result.exit_code == 1
    assert "judged 1/2 cases before the failure" in result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["case_id"] for r in rows] == ["q1"]
    assert "passed (" not in result.output


def test_run_prints_verdicts_judged_before_a_failure_to_stdout(cases_file, fake_llm):
    fake_llm('{"score": 1, "reason": "ok"}', "not json", "still not json")
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "llm", "--rubric", "r", "--model", "m"],
    )
    assert result.exit_code == 1
    assert json.loads(result.stdout.splitlines()[0])["case_id"] == "q1"
    assert "judged 1/2 cases before the failure" in result.output


def test_run_creates_no_output_when_the_first_case_fails(
    cases_file, tmp_path, fake_llm
):
    fake_llm("not json", "still not json")
    out = tmp_path / "verdicts.jsonl"
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "llm", "--rubric", "r", "--model", "m"]
        + ["-o", str(out)],
    )
    assert result.exit_code == 1
    assert "before the failure" not in result.output
    assert not out.exists()


def test_run_llm_judge_reports_missing_api_key(cases_file, monkeypatch):
    monkeypatch.delenv("EVALFORGE_TEST_KEY", raising=False)
    result = runner.invoke(
        app,
        [
            *["run", str(cases_file), "--judge", "llm", "--rubric", "r"],
            *["--model", "m", "--api-key-env", "EVALFORGE_TEST_KEY"],
        ],
    )
    assert result.exit_code == 1
    assert "EVALFORGE_TEST_KEY" in result.output
    assert "Traceback" not in result.output


def test_run_llm_judge_reports_http_failure(cases_file, monkeypatch):
    class Failing:
        def complete(self, system: str, user: str) -> str:
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("evalforge.cli.build_llm_client", lambda *args: Failing())
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "llm", "--rubric", "r", "--model", "m"],
    )
    assert result.exit_code == 1
    assert "connection refused" in result.output


def test_run_llm_judge_reports_malformed_provider_response(cases_file, monkeypatch):
    def factory(model: str, base_url: str, api_key_env: str):
        return OpenAICompatibleClient(
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
        )

    monkeypatch.setenv("EVALFORGE_TEST_KEY", "secret")
    monkeypatch.setattr("evalforge.cli.build_llm_client", factory)
    result = runner.invoke(
        app,
        [
            *["run", str(cases_file), "--judge", "llm", "--rubric", "r"],
            *["--model", "m", "--api-key-env", "EVALFORGE_TEST_KEY"],
        ],
    )
    assert result.exit_code == 1
    assert "unexpected response" in result.output
    assert "Traceback" not in result.output


def test_agreement_json_includes_precision_recall_f1(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": True, "q2": False})
    result = runner.invoke(app, ["agreement", str(verdicts), str(labels), "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert (data["precision"], data["recall"], data["f1"]) == (1.0, 1.0, 1.0)
    assert data["specificity"] == 1.0


def test_agreement_bootstrap_prints_and_serialises_intervals(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": True, "q2": False})
    args = ["agreement", str(verdicts), str(labels), "--bootstrap", "50", "--seed", "2"]

    text = runner.invoke(app, args)
    assert text.exit_code == 0, text.output
    assert "95% bootstrap interval (50 resamples, seed 2)" in text.output
    assert "  accuracy: [1.000, 1.000]" in text.output
    assert "  kappa:    [1.000, 1.000]" in text.output

    as_json = runner.invoke(app, [*args, "--json"])
    ci = json.loads(as_json.stdout)["ci"]
    assert ci["resamples"] == 50
    assert ci["kappa"] == {"low": 1.0, "high": 1.0}


def test_agreement_has_no_interval_section_by_default(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": True, "q2": False})
    result = runner.invoke(app, ["agreement", str(verdicts), str(labels)])
    assert "bootstrap" not in result.output
    assert (
        json.loads(
            runner.invoke(
                app, ["agreement", str(verdicts), str(labels), "--json"]
            ).stdout
        )["ci"]
        is None
    )


def test_agreement_rejects_negative_bootstrap(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": True, "q2": False})
    result = runner.invoke(
        app, ["agreement", str(verdicts), str(labels), "--bootstrap", "-1"]
    )
    assert result.exit_code == 2


def test_print_report_marks_undefined_intervals(capsys):
    from evalforge.agreement import agreement
    from evalforge.cli import print_report
    from evalforge.models import Verdict

    verdict = Verdict(case_id="a", judge="j", score=1.0, passed=True)
    print_report(agreement([verdict], {"a": True}, bootstrap=5))
    assert "  kappa:    undefined" in capsys.readouterr().out


def test_run_rejects_missing_output_directory(cases_file, tmp_path):
    out = tmp_path / "missing" / "verdicts.jsonl"
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "exact_match", "-o", str(out)]
    )
    assert result.exit_code == 1
    assert "directory does not exist" in result.output
    assert not out.parent.exists()


def test_run_checks_output_before_calling_the_llm_judge(
    cases_file, tmp_path, monkeypatch
):
    calls: list[str] = []

    class RecordingClient:
        def complete(self, system: str, user: str) -> str:
            calls.append(user)
            return '{"score": 1}'

    monkeypatch.setattr("evalforge.cli.build_llm_client", lambda *a: RecordingClient())
    result = runner.invoke(
        app,
        [
            *["run", str(cases_file), "--judge", "llm", "--rubric", "r"],
            *["--model", "m", "-o", str(tmp_path)],
        ],
    )
    assert result.exit_code == 1
    assert "is a directory" in result.output
    assert calls == []


def test_run_keeps_existing_output_when_the_check_fails(cases_file, tmp_path):
    out = tmp_path / "verdicts.jsonl"
    out.write_text("keep me\n", encoding="utf-8")
    missing = tmp_path / "cases-missing.jsonl"
    result = runner.invoke(
        app, ["run", str(missing), "--judge", "exact_match", "-o", str(out)]
    )
    assert result.exit_code == 1
    assert out.read_text(encoding="utf-8") == "keep me\n"


def test_run_llm_judge_max_attempts_allows_more_retries(cases_file, fake_llm):
    fake_llm("nope", "nope", '{"score": 1}', '{"score": 1}')
    result = runner.invoke(
        app,
        [
            *["run", str(cases_file), "--judge", "llm", "--rubric", "r"],
            *["--model", "m", "--max-attempts", "3"],
        ],
    )
    assert result.exit_code == 0, result.output
    assert "2/2 passed" in result.output


def test_run_llm_judge_default_attempts_is_two(cases_file, fake_llm):
    fake_llm("nope", "nope", '{"score": 1}', '{"score": 1}')
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "llm", "--rubric", "r", "--model", "m"],
    )
    assert result.exit_code == 1
    assert "after 2 attempts" in result.output


def test_run_max_attempts_rejected_for_other_judges(cases_file):
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "exact_match", "--max-attempts", "3"]
    )
    assert result.exit_code == 1
    assert "--max-attempts does not apply to --judge exact_match" in result.output


def test_run_max_attempts_must_be_positive(cases_file):
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "llm", "--max-attempts", "0"]
    )
    assert result.exit_code == 2


def test_run_refuses_to_overwrite_the_cases_file(cases_file):
    before = cases_file.read_text(encoding="utf-8")
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "exact_match", "-o", str(cases_file)],
    )
    assert result.exit_code == 1
    assert "must not be the cases file" in result.output
    assert cases_file.read_text(encoding="utf-8") == before


def test_run_refuses_a_respelled_path_to_the_cases_file(cases_file, tmp_path):
    before = cases_file.read_text(encoding="utf-8")
    respelled = tmp_path / "sub" / ".." / cases_file.name
    (tmp_path / "sub").mkdir()
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "exact_match", "-o", str(respelled)],
    )
    assert result.exit_code == 1
    assert "must not be the cases file" in result.output
    assert cases_file.read_text(encoding="utf-8") == before


def test_run_refuses_a_symlink_to_the_cases_file(cases_file, tmp_path):
    link = tmp_path / "link.jsonl"
    try:
        link.symlink_to(cases_file)
    except OSError:  # pragma: no cover - symlinks unavailable on this platform
        pytest.skip("symlinks not supported")
    before = cases_file.read_text(encoding="utf-8")
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "exact_match", "-o", str(link)]
    )
    assert result.exit_code == 1
    assert "must not be the cases file" in result.output
    assert cases_file.read_text(encoding="utf-8") == before


def test_agreement_show_disagreements_lists_wrong_cases(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": False, "q2": False})
    result = runner.invoke(
        app, ["agreement", str(verdicts), str(labels), "--show-disagreements"]
    )
    assert result.exit_code == 0, result.output
    assert "disagreements: 1" in result.output
    assert "q1: judge=pass human=fail" in result.output
    assert "q2:" not in result.output


def test_agreement_hides_disagreements_without_the_flag(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": False, "q2": False})
    result = runner.invoke(app, ["agreement", str(verdicts), str(labels)])
    assert "disagreements" not in result.output


def test_agreement_json_includes_disagreements_when_asked(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": False, "q2": False})
    result = runner.invoke(
        app,
        ["agreement", str(verdicts), str(labels), "--json", "--show-disagreements"],
    )
    report = json.loads(result.output)
    assert report["disagreements"] == [
        {"case_id": "q1", "judge_passed": True, "human_passed": False}
    ]


def test_version_flag_prints_version_and_exits() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == f"evalforge {__version__}"


class KeyedJudgeClient:
    """Thread-safe fake: the reply depends on the case, and the first one is slow."""

    def __init__(self, bad: str | None = None) -> None:
        self.bad = bad

    def complete(self, system: str, user: str) -> str:
        if "Balzac" not in user:
            time.sleep(0.05)
        if self.bad is not None and self.bad in user:
            return "not json"
        return '{"score": 0.0}' if "Balzac" in user else '{"score": 1.0}'


def llm_args(cases_file):
    return ["run", str(cases_file), "--judge", "llm", "--rubric", "r", "--model", "m"]


def test_run_workers_keeps_input_order(cases_file, monkeypatch):
    monkeypatch.setattr(
        "evalforge.cli.build_llm_client", lambda *args: KeyedJudgeClient()
    )
    serial = runner.invoke(app, llm_args(cases_file))
    parallel = runner.invoke(app, [*llm_args(cases_file), "--workers", "2"])
    assert parallel.exit_code == 0, parallel.output
    assert parallel.stdout == serial.stdout
    ids = [json.loads(line)["case_id"] for line in parallel.stdout.splitlines()]
    assert ids == ["q1", "q2"]
    assert "1/2 passed (llm_judge)" in parallel.output


def test_run_workers_keeps_verdicts_judged_before_a_failure(
    cases_file, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "evalforge.cli.build_llm_client", lambda *args: KeyedJudgeClient(bad="Balzac")
    )
    out = tmp_path / "verdicts.jsonl"
    result = runner.invoke(
        app, [*llm_args(cases_file), "--workers", "2", "-o", str(out)]
    )
    assert result.exit_code == 1
    assert "judged 1/2 cases before the failure" in result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["case_id"] for r in rows] == ["q1"]


def test_run_workers_works_with_deterministic_judges(cases_file):
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "exact_match", "--workers", "4"]
    )
    assert result.exit_code == 0, result.output
    assert [json.loads(line)["passed"] for line in result.stdout.splitlines()] == [
        True,
        False,
    ]


def test_run_rejects_zero_workers(cases_file):
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "exact_match", "--workers", "0"]
    )
    assert result.exit_code == 2


def test_run_contains_all_whole_word_ignores_phrases_inside_longer_words(cases_file):
    base = ["run", str(cases_file), "--judge", "contains_all", "--phrase", "hug"]

    default = runner.invoke(app, base)
    whole = runner.invoke(app, [*base, "--whole-word"])

    assert "1/2 passed (contains_all)" in default.output
    assert "0/2 passed (contains_all)" in whole.output


def test_run_contains_all_whole_word_matches_whole_phrase(cases_file):
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "contains_all"]
        + ["--phrase", "victor hugo", "--whole-word"],
    )

    assert result.exit_code == 0, result.output
    assert "1/2 passed (contains_all)" in result.output


def test_whole_word_is_rejected_for_other_judges(cases_file):
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "exact_match", "--whole-word"]
    )

    assert result.exit_code == 1
    assert "--whole-word does not apply to --judge exact_match" in result.output


def test_run_llm_judge_defaults_endpoint_options(cases_file, fake_llm):
    built = fake_llm('{"score": 1, "reason": "ok"}', '{"score": 1, "reason": "ok"}')
    result = runner.invoke(
        app,
        ["run", str(cases_file), "--judge", "llm", "--rubric", "r", "--model", "m"],
    )

    assert result.exit_code == 0, result.output
    assert built == [("m", "https://api.openai.com/v1", "OPENAI_API_KEY")]


def test_min_accuracy_passes_when_met(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": True, "q2": False})
    result = runner.invoke(
        app, ["agreement", str(verdicts), str(labels), "--min-accuracy", "1.0"]
    )
    assert result.exit_code == 0, result.output


def test_min_accuracy_fails_when_below_threshold(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": True, "q2": True})
    result = runner.invoke(
        app, ["agreement", str(verdicts), str(labels), "--min-accuracy", "0.8"]
    )
    assert result.exit_code == 1
    assert "accuracy: 0.500" in result.output
    assert "below --min-accuracy 0.8" in result.output


def test_min_accuracy_works_when_kappa_is_undefined(tmp_path):
    verdicts = tmp_path / "v.jsonl"
    verdicts.write_text('{"case_id": "a", "judge": "j", "score": 1, "passed": true}\n')
    labels = write_labels(tmp_path, {"a": True})
    result = runner.invoke(
        app, ["agreement", str(verdicts), str(labels), "--min-accuracy", "0.9"]
    )
    assert result.exit_code == 0, result.output


def test_min_accuracy_and_min_kappa_are_both_enforced(cases_file, tmp_path):
    verdicts = make_verdicts(cases_file, tmp_path)
    labels = write_labels(tmp_path, {"q1": True, "q2": False})
    result = runner.invoke(
        app,
        [
            "agreement",
            str(verdicts),
            str(labels),
            "--min-accuracy",
            "0.5",
            "--min-kappa",
            "1.0",
        ],
    )
    assert result.exit_code == 0, result.output


def write_numeric_cases(tmp_path, rows):
    path = tmp_path / "numeric.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


NUMERIC_CASES = [
    {"id": "n1", "input": "6*7?", "output": "So the total is 42.", "reference": "42"},
    {"id": "n2", "input": "pi?", "output": "About 3.141", "reference": "3.14"},
    {"id": "n3", "input": "sum?", "output": "no idea", "reference": "10"},
]


def test_run_numeric_match_exact_by_default(tmp_path):
    path = write_numeric_cases(tmp_path, NUMERIC_CASES)
    result = runner.invoke(app, ["run", str(path), "--judge", "numeric_match"])

    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert [r["passed"] for r in rows] == [True, False, False]
    assert "1/3 passed (numeric_match)" in result.output


def test_run_numeric_match_tolerance_options(tmp_path):
    path = write_numeric_cases(tmp_path, NUMERIC_CASES)
    absolute = runner.invoke(
        app, ["run", str(path), "--judge", "numeric_match", "--tolerance", "0.01"]
    )
    relative = runner.invoke(
        app, ["run", str(path), "--judge", "numeric_match", "--rel-tolerance", "0.01"]
    )

    assert "2/3 passed" in absolute.output
    assert "2/3 passed" in relative.output


def test_run_numeric_match_decimal_comma(tmp_path):
    rows = [
        {
            "id": "t1",
            "input": "?",
            "output": "Toplam 1.234,5 TL",
            "reference": "1234,5",
        },
        {"id": "t2", "input": "?", "output": "Toplam 1.234,5 TL", "reference": "1234"},
    ]
    path = write_numeric_cases(tmp_path, rows)
    turkish = runner.invoke(
        app, ["run", str(path), "--judge", "numeric_match", "--decimal-comma"]
    )

    assert "1/2 passed (numeric_match)" in turkish.output


def test_run_numeric_match_reports_a_reference_without_a_number(tmp_path):
    path = write_numeric_cases(
        tmp_path, [{"id": "x", "input": "?", "output": "42", "reference": "answer"}]
    )
    result = runner.invoke(app, ["run", str(path), "--judge", "numeric_match"])

    assert result.exit_code == 1
    assert "needs a number in the reference (case 'x')" in result.output


@pytest.mark.parametrize(
    "option", [["--tolerance", "0.1"], ["--rel-tolerance", "0.1"], ["--decimal-comma"]]
)
def test_numeric_options_are_rejected_for_other_judges(cases_file, option):
    result = runner.invoke(
        app, ["run", str(cases_file), "--judge", "exact_match", *option]
    )

    assert result.exit_code == 1
    assert f"{option[0]} does not apply to --judge exact_match" in result.output


def test_run_numeric_match_rejects_an_infinite_tolerance(tmp_path):
    path = write_numeric_cases(tmp_path, NUMERIC_CASES)
    result = runner.invoke(
        app, ["run", str(path), "--judge", "numeric_match", "--tolerance", "inf"]
    )

    assert result.exit_code == 1
    assert "tolerance must be a finite number" in result.output
