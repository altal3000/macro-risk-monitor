import pytest

import validate


@pytest.mark.parametrize("n_warnings, expected", [(0, 1.0), (3, 0.7), (10, 0.1), (25, 0.1)])
def test_quality_score_never_reaches_zero(n_warnings, expected):
    assert validate.compute_quality_score(["w"] * n_warnings) == pytest.approx(expected)
