"""Week 12 unit, error-handling, and Streamlit AppTest integration tests for main.py."""

from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import pytest

from src.app_backend import (
    DocumentValidationError,
    build_evaluation_comparison_figure,
    load_real_evaluation_metrics,
    resolve_model_status,
    run_ocr_session,
    validate_and_load_uploaded_document,
)
from src.config import INPUT_DIR, PROJECT_ROOT
from src.searchable_pdf import verify_searchable_pdf


def _encode_image_bytes(img: Image.Image, fmt: str) -> bytes:
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_validation_rejects_blank_invalid_unsupported_and_large_files(tmp_path: Path) -> None:
    """Input validator must raise clear DocumentValidationError for every error scenario."""
    # 1. Blank solid-white image
    blank_png = _encode_image_bytes(Image.new("RGB", (400, 400), color=(255, 255, 255)), "PNG")
    with pytest.raises(DocumentValidationError, match="Blank image"):
        validate_and_load_uploaded_document("blank.png", blank_png)

    # 2. Unsupported format
    with pytest.raises(DocumentValidationError, match="Unsupported format"):
        validate_and_load_uploaded_document("notes.docx", b"hello")

    # 3. Corrupted image bytes
    with pytest.raises(DocumentValidationError, match="Invalid or corrupted image"):
        validate_and_load_uploaded_document("broken.png", b"not-a-valid-png")

    # 4. Invalid / corrupted PDF header
    with pytest.raises(DocumentValidationError, match="Invalid PDF"):
        validate_and_load_uploaded_document("broken.pdf", b"not-a-pdf")

    # 5. Extension mismatch (PNG bytes named .jpg)
    sample_png_bytes = (INPUT_DIR / "sample_printed_document.png").read_bytes()
    with pytest.raises(DocumentValidationError, match="does not match"):
        validate_and_load_uploaded_document("mislabeled.jpg", sample_png_bytes)

    # 6. Oversized upload
    with pytest.raises(DocumentValidationError, match="exceeds"):
        validate_and_load_uploaded_document("huge.png", sample_png_bytes, max_file_size_mb=0.001)

    # 7. Empty 0-byte upload
    with pytest.raises(DocumentValidationError, match="empty"):
        validate_and_load_uploaded_document("empty.png", b"")


def test_model_checkpoint_resolution_and_pretrained_fallback(tmp_path: Path) -> None:
    """Valid checkpoints use fine-tuned mode; missing/corrupted checkpoints fall back to pretrained."""
    status_ok = resolve_model_status()
    assert status_ok.det_mode == "finetuned"
    assert status_ok.reco_mode == "finetuned"
    assert "Fine-Tuned" in status_ok.det_label
    assert "Fine-Tuned" in status_ok.reco_label

    bad_ckpt = tmp_path / "corrupt.pt"
    bad_ckpt.write_bytes(b"corrupted-checkpoint-payload" * 100)
    missing_ckpt = tmp_path / "missing.pt"

    status_fb = resolve_model_status(det_checkpoint=bad_ckpt, reco_checkpoint=missing_ckpt)
    assert status_fb.det_mode == "pretrained"
    assert status_fb.reco_mode == "pretrained"
    assert "Pretrained" in status_fb.det_label
    assert "Pretrained" in status_fb.reco_label


@pytest.mark.parametrize("ext", ["jpg", "png", "pdf"])
def test_run_ocr_session_formats_and_exports(ext: str, tmp_path: Path) -> None:
    """Backend pipeline must process JPG, PNG, and PDF and generate TXT/JSON/Searchable PDF."""
    sample_path = INPUT_DIR / f"sample_printed_document.{ext}"
    assert sample_path.exists()

    out = run_ocr_session(
        filename=sample_path.name,
        file_bytes=sample_path.read_bytes(),
        apply_preprocessing=True,
        apply_reading_order=True,
        detect_table_regions=True,
        prefer_gpu=True,
    )
    assert out.total_words >= 15
    assert 0.0 < out.mean_confidence <= 1.0
    assert out.timings_sec["total"] > 0.0
    assert len(out.txt_bytes.decode("utf-8").strip()) > 30

    parsed_json = json.loads(out.json_bytes.decode("utf-8"))
    assert parsed_json["total_recognized_words"] == out.total_words

    pdf_file = tmp_path / f"out_{ext}.pdf"
    pdf_file.write_bytes(out.pdf_bytes)
    pdf_stats = verify_searchable_pdf(pdf_file)
    assert pdf_stats["valid_pdf"] is True
    assert pdf_stats["extracted_char_count"] > 30


def test_run_ocr_session_handles_ocr_runtime_failure() -> None:
    """OCR inference exception must surface cleanly as a descriptive RuntimeError."""
    class _FailingPipeline:
        def run(self, _pages):
            raise RuntimeError("Simulated GPU OOM failure")

    sample_path = INPUT_DIR / "sample_printed_document.png"
    with pytest.raises(RuntimeError, match="OCR processing failed"):
        run_ocr_session(
            filename=sample_path.name,
            file_bytes=sample_path.read_bytes(),
            pipeline_instance=_FailingPipeline(),  # type: ignore[arg-type]
        )


def test_real_evaluation_metrics_loader_and_figure() -> None:
    """Evaluation dashboard loader must load real Weeks 6/8/9 JSON outputs."""
    data = load_real_evaluation_metrics()
    assert data["week6"] is not None
    assert data["week8"] is not None
    assert data["week9"] is not None
    fig = build_evaluation_comparison_figure(data)
    assert len(fig.axes) == 2


def test_streamlit_main_ui_modules_and_navigation_contract() -> None:
    """Verify main.py compiles cleanly, exposes the 6 required sidebar routes, and renders pages."""
    import ast
    import sys
    import types

    main_src = (PROJECT_ROOT / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(main_src)
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "render_app"
        for node in tree.body
    )

    # Lightweight Streamlit harness to exercise all 6 sidebar routes without opening sockets
    session_store: dict = {}

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _FakeCol(_Ctx):
        def metric(self, *_a, **_k):
            pass

        def image(self, *_a, **_k):
            pass

        def checkbox(self, _label, value=False, **_k):
            return value

        def slider(self, _label, _min, _max, value=0.0, **_k):
            return value

        def download_button(self, *_a, **_k):
            pass

    fake_st = types.ModuleType("streamlit")
    fake_st.session_state = session_store
    fake_st.set_page_config = lambda **_k: None
    fake_st.markdown = lambda *_a, **_k: None
    fake_st.title = lambda *_a, **_k: None
    fake_st.write = lambda *_a, **_k: None
    fake_st.caption = lambda *_a, **_k: None
    fake_st.divider = lambda: None
    fake_st.info = lambda *_a, **_k: None
    fake_st.success = lambda *_a, **_k: None
    fake_st.warning = lambda *_a, **_k: None
    fake_st.error = lambda *_a, **_k: None
    fake_st.image = lambda *_a, **_k: None
    fake_st.dataframe = lambda *_a, **_k: None
    fake_st.pyplot = lambda *_a, **_k: None
    fake_st.metric = lambda *_a, **_k: None
    fake_st.file_uploader = lambda *_a, **_k: None
    fake_st.text_area = lambda *_a, **_k: ""
    fake_st.checkbox = lambda _l, value=False, **_k: value
    fake_st.slider = lambda _l, _a, _b, value=0, **_k: value
    fake_st.selectbox = lambda _l, opts, **_k: opts[0] if opts else None
    fake_st.button = lambda *_a, **_k: False
    fake_st.download_button = lambda *_a, **_k: None
    fake_st.container = lambda: _Ctx()
    fake_st.expander = lambda *_a, **_k: _Ctx()
    fake_st.spinner = lambda *_a, **_k: _Ctx()
    fake_st.columns = lambda spec: [_FakeCol() for _ in range(spec if isinstance(spec, int) else len(spec))]
    fake_st.tabs = lambda labels: [_Ctx() for _ in labels]
    fake_st.cache_resource = lambda **_k: (lambda fn: fn)

    class _FakeSidebar(_Ctx):
        def radio(self, _label, options, **_k):
            return session_store.get("_nav_target", options[0])

    fake_st.sidebar = _FakeSidebar()
    fake_st.radio = lambda _l, options, **_k: options[0]

    saved_st = sys.modules.get("streamlit")
    saved_main = sys.modules.get("main")
    sys.modules["streamlit"] = fake_st
    try:
        sys.modules.pop("main", None)
        import importlib
        app_mod = importlib.import_module("main")
        assert app_mod.NAV_ITEMS == [
            "Home",
            "Upload Document",
            "OCR Processing",
            "Extracted Results",
            "Evaluation Metrics",
            "About Project",
        ]

        # Exercise all 6 views, including Extracted Results populated with real OCR output
        sample = INPUT_DIR / "sample_printed_document.png"
        session_store["uploaded_filename"] = sample.name
        session_store["uploaded_bytes"] = sample.read_bytes()
        session_store["uploaded_pages"] = validate_and_load_uploaded_document(
            sample.name, session_store["uploaded_bytes"]
        )
        session_store["ocr_output"] = run_ocr_session(
            filename=sample.name,
            file_bytes=session_store["uploaded_bytes"],
            apply_preprocessing=False,
            apply_reading_order=True,
            detect_table_regions=False,
            prefer_gpu=True,
        )

        for route in app_mod.NAV_ITEMS:
            session_store["_nav_target"] = route
            app_mod.render_app()
    finally:
        sys.modules.pop("main", None)
        if saved_main is not None:
            sys.modules["main"] = saved_main
        if saved_st is not None:
            sys.modules["streamlit"] = saved_st
