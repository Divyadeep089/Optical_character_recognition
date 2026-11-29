"""Week 1 functional and integration tests for docTR baseline OCR."""

import json
from pathlib import Path

import pytest

from demo.generate_sample_docs import ensure_sample_documents
from src.ocr_baseline import load_document, run_week1_ocr


def test_sample_documents_generated_and_loadable(tmp_path: Path) -> None:
    """Sample PDF, PNG, and JPG documents should generate and load into RGB arrays."""
    samples = ensure_sample_documents(tmp_path)
    for fmt in ("pdf", "png", "jpg"):
        assert samples[fmt].exists(), f"Missing sample {fmt}"
        pages = load_document(samples[fmt])
        assert len(pages) >= 1
        assert pages[0].ndim == 3
        assert pages[0].shape[2] == 3


def test_load_document_error_handling(tmp_path: Path) -> None:
    """Unsupported extensions and missing files must raise clear exceptions."""
    missing = tmp_path / "does_not_exist.png"
    with pytest.raises(FileNotFoundError):
        load_document(missing)

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        load_document(bad_file)


@pytest.mark.parametrize("fmt", ["png", "jpg", "pdf"])
def test_week1_end_to_end_ocr_formats(tmp_path: Path, fmt: str) -> None:
    """Real pretrained DBNet + CRNN OCR should succeed on PNG, JPG, and PDF inputs."""
    samples = ensure_sample_documents(tmp_path / "inputs")
    out_dir = tmp_path / f"out_{fmt}"

    summary = run_week1_ocr(
        input_path=samples[fmt],
        output_dir=out_dir,
        det_arch="db_resnet50",
        reco_arch="crnn_vgg16_bn",
        prefer_gpu=True,
        show_visualization=False,
    )

    # Verify generated files exist and are non-empty
    assert summary["json_path"].exists() and summary["json_path"].stat().st_size > 0
    assert summary["txt_path"].exists() and summary["txt_path"].stat().st_size > 0
    assert summary["viz_path"].exists() and summary["viz_path"].stat().st_size > 0

    # Verify extracted content from actual model inference
    assert "NORTHSTAR" in summary["extracted_text"].upper()
    assert summary["hierarchy_counts"]["pages"] >= 1
    assert summary["hierarchy_counts"]["blocks"] >= 1
    assert summary["hierarchy_counts"]["lines"] >= 1
    assert summary["hierarchy_counts"]["words"] >= 20
    assert 0.0 < summary["mean_confidence"] <= 1.0

    # Verify JSON export matches Pages -> Blocks -> Lines -> Words schema
    payload = json.loads(summary["json_path"].read_text(encoding="utf-8"))
    assert payload["metadata"]["det_arch"] == "db_resnet50"
    assert payload["metadata"]["reco_arch"] == "crnn_vgg16_bn"
    doctr_pages = payload["doctr_export"]["pages"]
    assert len(doctr_pages) >= 1
    first_word = doctr_pages[0]["blocks"][0]["lines"][0]["words"][0]
    assert "value" in first_word
    assert "confidence" in first_word
    assert "geometry" in first_word
