"""Color scales of the peak map."""

import pytest

from src.components.colormaps import COLORMAPS, colorscale
from src.components.viewer_panels import _sets_colorscale


@pytest.mark.parametrize("name", COLORMAPS)
def test_every_scale_rises_from_zero_to_one(name):
    stops = colorscale(name)
    fractions = [f for f, _ in stops]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0
    assert fractions == sorted(fractions)
    assert all(isinstance(c, str) for _, c in stops)


def test_default_is_the_peak_maps_former_scale():
    assert COLORMAPS[0] == "Portland"


def test_reverse_swaps_the_ends():
    stops = colorscale("Hot")
    reversed_stops = colorscale("Hot", reverse=True)
    assert reversed_stops[0] == [0.0, stops[-1][1]]
    assert reversed_stops[-1] == [1.0, stops[0][1]]
    assert [f for f, _ in reversed_stops] == sorted(f for f, _ in reversed_stops)


def test_unknown_scale_is_refused():
    with pytest.raises(ValueError):
        colorscale("Rainbowish")


def test_selector_only_with_an_insight_that_changes_colors():
    class Old:
        pass

    class New:
        def set_colorscale(self, colorscale, reversescale=None):
            pass

    assert not _sets_colorscale(Old())
    assert _sets_colorscale(New())
