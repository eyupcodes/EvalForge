"""Allow ``python -m evalforge`` as an alternative to the ``evalforge`` script."""

from evalforge.cli import app

app(prog_name="evalforge")
