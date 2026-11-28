"""Paths and fonts for regenerating the release from a repository checkout."""
import json
import os
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

PAPER = Path(__file__).resolve().parent
RELEASE = PAPER.parent
ROOT = RELEASE.parents[1]
BUILD = RELEASE / "_build"
SOURCE_FILES = json.loads((PAPER / "source_inventory.json").read_text(encoding="utf-8"))


def register_fonts():
    BUILD.mkdir(exist_ok=True)
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    fonts = [
        ("Body", "times.ttf", "LiberationSerif-Regular.ttf", "Times-Roman"),
        ("Bold", "timesbd.ttf", "LiberationSerif-Bold.ttf", "Times-Bold"),
        ("Mono", "cour.ttf", "LiberationMono-Regular.ttf", "Courier"),
        ("Arial", "arial.ttf", "LiberationSans-Regular.ttf", "Helvetica"),
        ("ArialBold", "arialbd.ttf", "LiberationSans-Bold.ttf", "Helvetica-Bold"),
    ]
    for alias, windows, liberation, fallback in fonts:
        candidates = [windows_fonts / windows]
        if font_folder := os.environ.get("APMCM_FONT_DIR"):
            candidates[:0] = [Path(font_folder) / windows, Path(font_folder) / liberation]
        candidates.extend(Path("/usr/share/fonts/truetype") / d / liberation for d in ("liberation2", "liberation"))
        for path in candidates:
            if path.is_file():
                pdfmetrics.registerFont(TTFont(alias, str(path)))
                break
        else:
            pdfmetrics.registerFont(pdfmetrics.Font(alias, fallback, "WinAnsiEncoding"))
