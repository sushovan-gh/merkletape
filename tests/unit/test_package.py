import subprocess
import sys

import merkletape
from merkletape.cli import main


def test_version() -> None:
    assert merkletape.__version__ == "0.1.0.dev0"


def test_cli_help_exits_zero() -> None:
    assert main([]) == 0


def test_module_entry_point_version() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "merkletape", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "merkletape 0.1.0.dev0" in out.stdout
