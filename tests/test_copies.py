"""The code copied from linker-sim-isaac is unchanged (opt-in: needs a linker-sim-isaac checkout).

    LINKER_ISAAC_CHECKOUT=~/linker-sim-isaac uv run pytest tests/test_copies.py
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

CHECKOUT = os.environ.get("LINKER_ISAAC_CHECKOUT")
TOOL = Path(__file__).parents[1] / "tools" / "check_copies.py"


@pytest.mark.skipif(not CHECKOUT, reason="set LINKER_ISAAC_CHECKOUT to a linker-sim-isaac checkout")
def test_shared_definitions_match_isaac():
    result = subprocess.run([sys.executable, str(TOOL), CHECKOUT], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
