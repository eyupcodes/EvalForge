"""Command line interface: run judges over JSONL datasets and measure agreement."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import httpx
import typer

from evalforge import __version__
from evalforge.agreement import AgreementReport, agreement
from evalforge.io import (
    JsonlError,
    read_cases,
    read_labels,
    read_verdicts,
    write_verdicts,
)
from evalforge.judges import (
    ContainsAllJudge,
    ExactMatchJudge,
    Judge,
    NumericMatchJudge,
    RegexJudge,
    TokenF1Judge,
)
from evalforge.judges.llm import JudgeClient, LLMJudge, OpenAICompatibleClient
from evalforge.models import Case, Verdict

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"

app = typer.Typer(
    help="Run EvalForge judges over JSONL datasets.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"evalforge {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show the version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Run EvalForge judges over JSONL datasets."""


class JudgeName(StrEnum):
    exact_match = "exact_match"
    contains_all = "contains_all"
    regex = "regex"
    token_f1 = "token_f1"
    numeric_match = "numeric_match"
    llm = "llm"


def fail(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code=1)


# Options each judge reads; any other judge-specific option is rejected.
OPTION_JUDGES = {
    "--threshold": {JudgeName.token_f1, JudgeName.contains_all, JudgeName.llm},
    "--phrase": {JudgeName.contains_all},
    "--pattern": {JudgeName.regex},
    "--case-sensitive": {JudgeName.regex},
    "--whole-word": {JudgeName.contains_all},
    "--tolerance": {JudgeName.numeric_match},
    "--rel-tolerance": {JudgeName.numeric_match},
    "--decimal-comma": {JudgeName.numeric_match},
    "--rubric": {JudgeName.llm},
    "--model": {JudgeName.llm},
    "--base-url": {JudgeName.llm},
    "--api-key-env": {JudgeName.llm},
    "--max-attempts": {JudgeName.llm},
}


def reject_inapplicable_options(name: JudgeName, given: dict[str, object]) -> None:
    for option, judges in OPTION_JUDGES.items():
        if given.get(option) and name not in judges:
            fail(f"{option} does not apply to --judge {name.value}")


def check_output_path(path: Path | None, cases: Path | None = None) -> None:
    """Fail before any judging if ``path`` cannot be written.

    Nothing is created or truncated, so a failed run leaves an existing file alone.
    ``cases`` is the input file: writing verdicts over it would destroy the dataset.
    """
    if path is None:
        return
    if (
        cases is not None
        and cases.exists()
        and path.exists()
        and os.path.samefile(cases, path)
    ):
        fail(f"--output must not be the cases file: {path}")
    if path.is_dir():
        fail(f"cannot write {path}: is a directory")
    parent = path.absolute().parent
    if not parent.is_dir():
        fail(f"cannot write {path}: directory does not exist: {parent}")
    target = path if path.exists() else parent
    if not os.access(target, os.W_OK):
        fail(f"cannot write {path}: permission denied")


def build_llm_client(model: str, base_url: str, api_key_env: str) -> JudgeClient:
    return OpenAICompatibleClient(
        model=model, base_url=base_url, api_key_env=api_key_env
    )


def build_judge(
    name: JudgeName,
    threshold: float | None,
    phrases: list[str],
    pattern: str | None,
    rubric: str | None = None,
    model: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    max_attempts: int | None = None,
    case_sensitive: bool = False,
    whole_word: bool = False,
    tolerance: float | None = None,
    rel_tolerance: float | None = None,
    decimal_comma: bool = False,
) -> Judge:
    if name is JudgeName.exact_match:
        return ExactMatchJudge()
    if name is JudgeName.numeric_match:
        try:
            return NumericMatchJudge(
                tolerance=tolerance or 0.0,
                rel_tolerance=rel_tolerance or 0.0,
                decimal_comma=decimal_comma,
            )
        except ValueError as exc:
            fail(str(exc))
    if name is JudgeName.llm:
        if not rubric:
            fail("--judge llm needs --rubric")
        if not model:
            fail("--judge llm needs --model")
        client = build_llm_client(model, base_url, api_key_env)
        return LLMJudge(
            client,
            rubric,
            0.5 if threshold is None else threshold,
            2 if max_attempts is None else max_attempts,
        )
    if name is JudgeName.token_f1:
        return TokenF1Judge() if threshold is None else TokenF1Judge(threshold)
    if name is JudgeName.contains_all:
        if not phrases:
            fail("--judge contains_all needs at least one --phrase")
        return ContainsAllJudge(
            phrases, 1.0 if threshold is None else threshold, whole_word=whole_word
        )
    if pattern is None:
        fail("--judge regex needs --pattern")
    try:
        return RegexJudge(pattern, flags=0 if case_sensitive else re.IGNORECASE)
    except re.error as exc:
        fail(f"invalid --pattern: {exc}")


def emit_verdicts(verdicts: list[Verdict], output: Path | None) -> None:
    if output is None:
        for verdict in verdicts:
            sys.stdout.write(verdict.model_dump_json() + "\n")
    else:
        write_verdicts(verdicts, output)


def iter_verdicts(judge: Judge, cases: list[Case], workers: int) -> Iterator[Verdict]:
    """Yield one verdict per case in input order, judging up to ``workers`` at once.

    Stops at the first failing case in input order; cases not started by then
    are cancelled so a failing run does not keep spending on later calls.
    """
    if workers <= 1:
        for case in cases:
            yield judge.judge(case)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(judge.judge, case) for case in cases]
        try:
            for future in futures:
                yield future.result()
        finally:
            for future in futures:
                future.cancel()


@app.command()
def run(
    cases: Annotated[Path, typer.Argument(help="JSONL file of cases.")],
    judge: Annotated[JudgeName, typer.Option(help="Judge to run.")],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write verdicts here.")
    ] = None,
    threshold: Annotated[
        float | None,
        typer.Option(
            min=0.0, max=1.0, help="Pass threshold (token_f1, contains_all, llm)."
        ),
    ] = None,
    phrase: Annotated[
        list[str] | None, typer.Option(help="Required phrase (contains_all).")
    ] = None,
    pattern: Annotated[str | None, typer.Option(help="Regex (regex judge).")] = None,
    case_sensitive: Annotated[
        bool,
        typer.Option(
            "--case-sensitive",
            help="Match case-sensitively (regex judge; default ignores case).",
        ),
    ] = False,
    whole_word: Annotated[
        bool,
        typer.Option(
            "--whole-word",
            help="Count a phrase only as whole words, not inside a longer word "
            "(contains_all judge).",
        ),
    ] = False,
    tolerance: Annotated[
        float | None,
        typer.Option(
            min=0.0,
            help="Allowed absolute difference (numeric_match judge; default 0).",
        ),
    ] = None,
    rel_tolerance: Annotated[
        float | None,
        typer.Option(
            min=0.0,
            help="Allowed difference as a share of the reference "
            "(numeric_match judge; default 0).",
        ),
    ] = None,
    decimal_comma: Annotated[
        bool,
        typer.Option(
            "--decimal-comma",
            help="Read 1.234,5 as 1234.5 (numeric_match judge).",
        ),
    ] = False,
    rubric: Annotated[
        str | None, typer.Option(help="Grading rubric (llm judge).")
    ] = None,
    model: Annotated[str | None, typer.Option(help="Judge model (llm judge).")] = None,
    base_url: Annotated[
        str | None,
        typer.Option(
            help=f"OpenAI-compatible endpoint (llm judge; default {DEFAULT_BASE_URL})."
        ),
    ] = None,
    api_key_env: Annotated[
        str | None,
        typer.Option(
            help="Environment variable holding the API key "
            f"(llm judge; default {DEFAULT_API_KEY_ENV})."
        ),
    ] = None,
    max_attempts: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Attempts per case for a malformed reply (llm judge; default 2).",
        ),
    ] = None,
    min_pass_rate: Annotated[
        float | None,
        typer.Option(
            min=0.0,
            max=1.0,
            help="Exit 1 if the share of passed cases is below this value.",
        ),
    ] = None,
    workers: Annotated[
        int,
        typer.Option(
            min=1,
            help="Cases judged at once (default 1); output order is unchanged.",
        ),
    ] = 1,
) -> None:
    """Judge every case and write one verdict per line (stdout by default)."""
    reject_inapplicable_options(
        judge,
        {
            "--threshold": threshold is not None,
            "--phrase": phrase,
            "--pattern": pattern is not None,
            "--case-sensitive": case_sensitive,
            "--whole-word": whole_word,
            "--tolerance": tolerance is not None,
            "--rel-tolerance": rel_tolerance is not None,
            "--decimal-comma": decimal_comma,
            "--rubric": rubric is not None,
            "--model": model is not None,
            "--base-url": base_url is not None,
            "--api-key-env": api_key_env is not None,
            "--max-attempts": max_attempts is not None,
        },
    )
    selected = build_judge(
        judge,
        threshold,
        phrase or [],
        pattern,
        rubric,
        model,
        base_url or DEFAULT_BASE_URL,
        api_key_env or DEFAULT_API_KEY_ENV,
        max_attempts,
        case_sensitive,
        whole_word,
        tolerance,
        rel_tolerance,
        decimal_comma,
    )
    check_output_path(output, cases)
    verdicts: list[Verdict] = []
    try:
        loaded = read_cases(cases)
        try:
            for verdict in iter_verdicts(selected, loaded, workers):
                verdicts.append(verdict)
        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
            if not verdicts:
                raise
            # Keep what was already judged (and paid for) before failing.
            emit_verdicts(verdicts, output)
            raise RuntimeError(
                f"{exc} (judged {len(verdicts)}/{len(loaded)} cases before the "
                "failure; the verdicts written are incomplete)"
            ) from exc
        emit_verdicts(verdicts, output)
    except (JsonlError, ValueError, OSError, RuntimeError, httpx.HTTPError) as exc:
        fail(str(exc))
    passed = sum(v.passed for v in verdicts)
    typer.echo(f"{passed}/{len(verdicts)} passed ({selected.name})", err=True)
    if min_pass_rate is not None and passed / len(verdicts) < min_pass_rate:
        fail(
            f"pass rate {passed / len(verdicts):.3f} is below "
            f"--min-pass-rate {min_pass_rate}"
        )


@app.command("agreement")
def agreement_command(
    verdicts: Annotated[Path, typer.Argument(help="Verdict JSONL from `run`.")],
    labels: Annotated[Path, typer.Argument(help="JSONL of case_id/human_pass.")],
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the report as one JSON object.")
    ] = False,
    min_kappa: Annotated[
        float | None,
        typer.Option(
            min=-1.0,
            max=1.0,
            help="Exit 1 if kappa is below this value or undefined.",
        ),
    ] = None,
    min_accuracy: Annotated[
        float | None,
        typer.Option(
            min=0.0,
            max=1.0,
            help="Exit 1 if accuracy is below this value.",
        ),
    ] = None,
    bootstrap: Annotated[
        int,
        typer.Option(
            min=0,
            help="Bootstrap resamples for 95% intervals (0: off).",
        ),
    ] = 0,
    seed: Annotated[int, typer.Option(help="Seed for --bootstrap.")] = 0,
    show_disagreements: Annotated[
        bool,
        typer.Option(
            "--show-disagreements",
            help="List the cases where the judge and the human label differ.",
        ),
    ] = False,
) -> None:
    """Compare judge verdicts with human pass/fail labels."""
    try:
        report = agreement(
            read_verdicts(verdicts),
            read_labels(labels),
            bootstrap=bootstrap,
            seed=seed,
            disagreements=show_disagreements,
        )
    except (JsonlError, ValueError) as exc:
        fail(str(exc))
    if as_json:
        typer.echo(report.model_dump_json())
    else:
        print_report(report)
    if min_accuracy is not None and report.accuracy < min_accuracy:
        fail(f"accuracy {report.accuracy:.3f} is below --min-accuracy {min_accuracy}")
    if min_kappa is not None:
        if report.kappa is None:
            fail(f"kappa is undefined, cannot demonstrate --min-kappa {min_kappa}")
        if report.kappa < min_kappa:
            fail(f"kappa {report.kappa:.3f} is below --min-kappa {min_kappa}")


def print_report(report: AgreementReport) -> None:

    def show(value: float | None) -> str:
        return "undefined" if value is None else f"{value:.3f}"

    matrix = report.confusion
    typer.echo(f"cases:    {report.n}")
    typer.echo(f"accuracy: {report.accuracy:.3f}")
    typer.echo(f"kappa:    {show(report.kappa)}")
    typer.echo(f"precision: {show(report.precision)}")
    typer.echo(f"recall:    {show(report.recall)}")
    typer.echo(f"f1:        {show(report.f1)}")
    typer.echo(f"specificity: {show(report.specificity)}")
    typer.echo(f"tp={matrix.tp} fp={matrix.fp} fn={matrix.fn} tn={matrix.tn}")
    if report.ci is not None:
        ci = report.ci

        def span(low: float | None, high: float | None) -> str:
            if low is None or high is None:
                return "undefined"
            return f"[{low:.3f}, {high:.3f}]"

        typer.echo(
            f"{ci.level:.0%} bootstrap interval "
            f"({ci.resamples} resamples, seed {ci.seed})"
        )
        typer.echo(f"  accuracy: {span(ci.accuracy.low, ci.accuracy.high)}")
        typer.echo(f"  kappa:    {span(ci.kappa.low, ci.kappa.high)}")
    if report.disagreements is not None:
        typer.echo(f"disagreements: {len(report.disagreements)}")
        for item in report.disagreements:
            judge = "pass" if item.judge_passed else "fail"
            human = "pass" if item.human_passed else "fail"
            typer.echo(f"  {item.case_id}: judge={judge} human={human}")
