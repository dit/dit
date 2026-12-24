"""
Smoke test for examples/example_factorizations.py.
"""

import runpy
from pathlib import Path

SCRIPT = Path(__file__).parents[2] / "examples" / "example_factorizations.py"


def test_example_recovers_the_structure(capsys):
    """The walkthrough recovers both mechanisms and their matroids, through both kinds of noise."""
    runpy.run_path(str(SCRIPT), run_name="__main__")
    out = capsys.readouterr().out
    assert out.count("certified finest") == 2
    assert out.count("U(1,2) + U(1,2) + U(1,2)") == 3
    assert "triadic, independent noise dropped: U(1,3) + U(2,3)" in out
    assert "triadic, mixed noise, each factor denoised: U(2,3) + U(1,3)" in out
    assert "with tol=0.2: [(0, 1), (0, 2), (1, 2)]" in out
    assert "with tol=0.2: [(0, 1, 2), (0, 1, 2)]" in out
