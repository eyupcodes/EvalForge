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
