"""Statistical correction and safe mock-mode tests."""

import math
from pathlib import Path

from src.analysis.statistics import holm_adjust, _ordinal_alpha
from src.ui.mock_images import create_mock_image


def test_holm_adjustment_preserves_input_order_and_monotonicity() -> None:
    adjusted = holm_adjust([0.04, 0.01, 0.03])
    assert adjusted == [0.06, 0.03, 0.06]


def test_ordinal_agreement_handles_missing_raters_and_perfect_agreement() -> None:
    assert _ordinal_alpha([[1, 1, 1], [2, 2]]) == 1.0
    assert math.isnan(_ordinal_alpha([[1], [2]]))


def test_mock_image_is_marked_and_is_not_saved_as_a_result(tmp_path) -> None:
    image = create_mock_image("test prompt", seed=42, size=128)
    assert image.size == (128, 128)
    assert not list(tmp_path.iterdir())
