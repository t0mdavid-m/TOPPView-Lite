"""Color scales the peak map can be drawn with.

Each is passed to the Heatmap as ``[fraction, color]`` stops, so it does not
depend on which scale names the browser's plotting library knows.
"""

from typing import Any, List

import plotly.colors

# Shown in this order; the first is the peak map's default.
COLORMAPS: List[str] = [
    "Portland",
    "Viridis",
    "Plasma",
    "Inferno",
    "Magma",
    "Jet",
    "Hot",
    "Blackbody",
    "Greys",
]


def colorscale(name: str, reverse: bool = False) -> List[List[Any]]:
    """The ``[fraction, color]`` stops of a color scale, from 0 to 1."""
    if name not in COLORMAPS:
        raise ValueError(f"Unknown color scale: {name}")
    stops = [[float(fraction), color] for fraction, color in plotly.colors.get_colorscale(name)]
    if reverse:
        stops = [[1.0 - fraction, color] for fraction, color in reversed(stops)]
    return stops
