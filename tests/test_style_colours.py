"""Chart colours must be readable on the card colour of their theme."""
import sys
from pathlib import Path

import pytest

# The dashboard code lives in app/, so add that folder to Python's search path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from style import CHART_COLOURS, PALETTES  # noqa: E402

MIN_CONTRAST = 3.0  # WCAG minimum for graphics such as chart lines


def luminance(hex_colour: str) -> float:
    def linear(channel: float) -> float:
        if channel <= 0.03928:
            return channel / 12.92
        return ((channel + 0.055) / 1.055) ** 2.4

    r, g, b = (int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)


def contrast(first: str, second: str) -> float:
    lighter, darker = sorted((luminance(first), luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_chart_colours_are_readable_on_the_card(mode):
    card = PALETTES[mode]["card"]
    for colour in CHART_COLOURS[mode]:
        assert contrast(colour, card) >= MIN_CONTRAST, f"{colour} is hard to see on {card}"


def test_black_on_white_has_contrast_21():
    assert contrast("#000000", "#FFFFFF") == pytest.approx(21.0)