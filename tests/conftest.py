from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest

from app.core.config import Settings
from app.pipeline import RAGPipeline

PAGES = [
    "Photosynthesis converts light energy into chemical energy. Chloroplasts contain chlorophyll, "
    "which absorbs sunlight. The process produces glucose and oxygen from carbon dioxide and water.",
    "The Transformer architecture relies on scaled dot-product attention. Multi-head attention lets the model "
    "attend to different representation subspaces jointly. Positional encodings inject word order information.",
    "Reciprocal rank fusion merges ranked lists from BM25 and dense retrievers. Hybrid search often improves recall "
    "because lexical and semantic signals complement each other.",
]


def make_pdf(path: Path, pages: list[str] = PAGES) -> Path:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 750), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    root = Path(__file__).resolve().parents[1]
    return Settings(data_dir=tmp_path / "data", results_dir=tmp_path / "results", configs_dir=root / "configs")


@pytest.fixture()
def sample_pdf(tmp_path: Path) -> Path:
    return make_pdf(tmp_path / "sample.pdf")


@pytest.fixture()
def pipeline(settings: Settings, sample_pdf: Path) -> RAGPipeline:
    p = RAGPipeline(settings)
    p.ingest_pdf(sample_pdf)
    return p
