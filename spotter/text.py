"""Font lookup for titles (drawn with Pillow in typo.py; no ffmpeg drawtext needed)."""
from pathlib import Path

from PIL import ImageFont

FONTS = ["/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
         "/System/Library/Fonts/Avenir Next Condensed.ttc", "/System/Library/Fonts/HelveticaNeue.ttc"]


def font(size):
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()
