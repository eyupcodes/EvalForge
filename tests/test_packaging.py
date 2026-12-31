from importlib import resources


def test_package_ships_py_typed_marker() -> None:
    """PEP 561: downstream type checkers only use our annotations with this marker."""
    assert resources.files("evalforge").joinpath("py.typed").is_file()


def test_version_matches_pyproject() -> None:
    """``evalforge.__version__`` must be bumped together with ``pyproject.toml``."""
    import tomllib
    from pathlib import Path

    import evalforge

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"][
        "version"
    ]
    assert evalforge.__version__ == declared


def test_python_dash_m_runs_the_cli() -> None:
    """``python -m evalforge`` works where the console script is not on PATH."""
    import subprocess
    import sys

    import evalforge

    result = subprocess.run(
        [sys.executable, "-m", "evalforge", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"evalforge {evalforge.__version__}"


def test_python_dash_m_reports_errors_with_exit_status_1(tmp_path) -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "evalforge", "run", str(tmp_path / "missing.jsonl")]
        + ["--judge", "exact_match"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "missing.jsonl" in result.stderr
