"""Tests for project configuration and helper scripts."""

from pathlib import Path

import docx

import config
from scripts.make_notes_docx import convert_markdown_to_docx


def test_config_constants_and_paths() -> None:
    assert config.SEED == 42
    assert config.ROOT_DIR.exists()
    assert config.OPEN_METEO_ELEVATION_URL.startswith("https://")
    assert config.NASA_POWER_URL.startswith("https://")
    assert len(config.SOIL_AND_CLIMATE_COLS) == 7
    assert config.LAPSE_RATE_C_PER_M == 0.0065


def test_make_notes_docx_roundtrip(tmp_path: Path) -> None:
    sample_md = tmp_path / "sample.md"
    sample_md.write_text(
        "# Sample Title\n\n"
        "## Section One\n\n"
        "> KEY WORDS\n"
        "> **API**: A way for two programs to talk.\n\n"
        "- Bullet **item** one\n"
        "1. Numbered item\n\n"
        "| Col A | Col B |\n"
        "|---|---|\n"
        "| 1 | 2 |\n",
        encoding="utf-8",
    )
    out_docx = convert_markdown_to_docx(sample_md)
    assert out_docx.exists()
    loaded = docx.Document(out_docx)
    headings = [p.text for p in loaded.paragraphs if p.style.name.startswith("Heading")]
    assert "Sample Title" in headings
    assert "Section One" in headings
    assert len(loaded.tables) == 2  # 1 keywords box + 1 markdown table
