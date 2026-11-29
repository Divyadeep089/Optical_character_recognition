"""Printed Document OCR System — Streamlit Web Application (Week 12)."""

from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.app_backend import (
    DEFAULT_MAX_FILE_SIZE_MB,
    DocumentValidationError,
    ModelResolutionStatus,
    OCRSessionOutput,
    build_evaluation_comparison_figure,
    get_builtin_sample_documents,
    load_real_evaluation_metrics,
    resolve_model_status,
    run_ocr_session,
    validate_and_load_uploaded_document,
)
from src.config import OUTPUT_DIR, ensure_project_directories, get_compute_device
from src.pipeline import READING_ORDER_LIMITATIONS, CustomOCRPipeline, PipelineConfig
from src.week11_postprocessing import WEEK11_LIMITATIONS


st.set_page_config(
    page_title="Printed Document OCR System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS = [
    "Home",
    "Upload Document",
    "OCR Processing",
    "Extracted Results",
    "Evaluation Metrics",
    "About Project",
]


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .main-banner {
            padding: 1.15rem 1.4rem;
            border-radius: 12px;
            background: linear-gradient(120deg, #0f172a 0%, #1e3a5f 100%);
            color: #f8fafc;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(255, 255, 255, 0.12);
        }
        .main-banner h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: #ffffff;
        }
        .main-banner p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            color: #cbd5e1;
        }
        .status-pill {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .pill-ft {
            background-color: #dcfce7;
            color: #166534;
            border: 1px solid #86efac;
        }
        .pill-pt {
            background-color: #fef3c7;
            color: #92400e;
            border: 1px solid #fcd34d;
        }
        .card-box {
            padding: 0.9rem 1rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.35);
            background-color: rgba(248, 250, 252, 0.04);
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _get_cached_model_status() -> ModelResolutionStatus:
    return resolve_model_status()


@st.cache_resource(show_spinner="Loading OCR models onto device...")
def _get_cached_pipeline(
    det_ckpt_str: str,
    reco_ckpt_str: str,
    prefer_gpu: bool,
    apply_reading_order: bool,
) -> CustomOCRPipeline:
    det_path = Path(det_ckpt_str) if det_ckpt_str else None
    reco_path = Path(reco_ckpt_str) if reco_ckpt_str else None
    return CustomOCRPipeline(
        PipelineConfig(
            det_checkpoint=det_path,
            reco_checkpoint=reco_path,
            apply_preprocessing=False,
            apply_reading_order=apply_reading_order,
            det_box_thresh=0.10,
            prefer_gpu=prefer_gpu,
        )
    )


def _render_model_badge(status: ModelResolutionStatus) -> None:
    det_cls = "pill-ft" if status.det_mode == "finetuned" else "pill-pt"
    reco_cls = "pill-ft" if status.reco_mode == "finetuned" else "pill-pt"
    st.markdown(
        f"<span class='status-pill {det_cls}'>Detector: {status.det_label}</span><br/>"
        f"<span class='status-pill {reco_cls}'>Recognizer: {status.reco_label}</span>",
        unsafe_allow_html=True,
    )


def _render_header(subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="main-banner">
            <h1>Printed Document OCR System</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _page_home(model_status: ModelResolutionStatus) -> None:
    _render_header(
        "End-to-End Deep Learning OCR Dashboard — Preprocessing, DBNet Detection, CRNN Recognition, Table Localization & Structured Exports"
    )
    device_info = get_compute_device(prefer_gpu=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detector Model", model_status.det_label)
    c2.metric("Recognizer Model", model_status.reco_label)
    c3.metric("Compute Device", device_info.device_name if device_info.cuda_available else "CPU")
    c4.metric("Supported Formats", "JPG, PNG, PDF")

    st.markdown("### Pipeline Capabilities")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            <div class="card-box">
            <b>1. Input Validation & Preprocessing</b><br/>
            Safely validates JPG, PNG, and multi-page PDF uploads (rejecting blank, corrupted, oversized, or unsupported files), then optionally runs OpenCV NLM denoising, Gaussian smoothing, and skew correction.
            </div>
            <div class="card-box">
            <b>2. Fine-Tuned Deep OCR Engine</b><br/>
            Combines docTR <code>db_resnet50</code> text localization with <code>crnn_vgg16_bn</code> CTC recognition on GPU/CPU, preferring validated fine-tuned checkpoints with automatic pretrained fallback.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="card-box">
            <b>3. Layout, Reading Order & Table Detection</b><br/>
            Preserves single-column order while un-scrambling multi-column academic & newspaper layouts, and localizes ruled tables via adaptive thresholding and <code>(40,1)/(1,40)</code> morphological kernels.
            </div>
            <div class="card-box">
            <b>4. Structured Exports & Searchable PDFs</b><br/>
            Download extracted results directly as plain <b>TXT</b>, rich word/table/confidence <b>JSON</b>, and selectable/searchable <b>PDF</b> with an aligned invisible text layer.
            </div>
            """,
            unsafe_allow_html=True,
        )

    eval_data = load_real_evaluation_metrics()
    w8 = eval_data.get("week8") or {}
    w9 = eval_data.get("week9") or {}
    if w8 and w9:
        st.markdown("### Saved Benchmark Highlights (Real Validation Evaluations)")
        pre_det = w8.get("pretrained_eval", {})
        pre_rec = w9.get("pretrained_val_eval", {})
        ft_rec = w9.get("finetuned_val_eval", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pretrained DBNet F1", f"{pre_det.get('f1', 0.0):.4f}")
        m2.metric("Fine-Tuned CRNN CER", f"{ft_rec.get('cer', 0.0):.4f}", delta=f"{ft_rec.get('cer', 0.0) - pre_rec.get('cer', 0.0):+.4f}")
        m3.metric("Fine-Tuned CRNN WER", f"{ft_rec.get('wer', 0.0):.4f}", delta=f"{ft_rec.get('wer', 0.0) - pre_rec.get('wer', 0.0):+.4f}")
        m4.metric("Fine-Tuned Word Accuracy", f"{ft_rec.get('recognition_accuracy', 0.0)*100:.2f}%")


def _page_upload_document() -> None:
    _render_header("Upload JPG, PNG, or PDF documents with integrity and blank-page validation")

    uploaded = st.file_uploader(
        f"Choose a document (JPG, JPEG, PNG, PDF — max {DEFAULT_MAX_FILE_SIZE_MB:.0f} MB)",
        accept_multiple_files=False,
        key="doc_uploader",
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        try:
            pages = validate_and_load_uploaded_document(uploaded.name, raw_bytes)
            st.session_state["uploaded_filename"] = uploaded.name
            st.session_state["uploaded_bytes"] = raw_bytes
            st.session_state["uploaded_pages"] = pages
            st.session_state.pop("upload_error", None)
        except DocumentValidationError as exc:
            st.session_state["upload_error"] = str(exc)
            st.session_state.pop("uploaded_pages", None)
        except Exception as exc:
            st.session_state["upload_error"] = f"Unexpected error loading file: {exc}"
            st.session_state.pop("uploaded_pages", None)

    # Optional built-in project sample loader for quick evaluation
    samples = get_builtin_sample_documents()
    if samples:
        with st.expander("Or load an existing sample document from the project"):
            sample_names = [p.name for p in samples]
            chosen = st.selectbox("Select sample document", sample_names)
            if st.button("Load Selected Sample", width="content"):
                chosen_path = next(p for p in samples if p.name == chosen)
                sample_bytes = chosen_path.read_bytes()
                try:
                    pages = validate_and_load_uploaded_document(chosen_path.name, sample_bytes)
                    st.session_state["uploaded_filename"] = chosen_path.name
                    st.session_state["uploaded_bytes"] = sample_bytes
                    st.session_state["uploaded_pages"] = pages
                    st.session_state.pop("upload_error", None)
                    st.success(f"Loaded sample '{chosen_path.name}' ({len(pages)} page(s)).")
                except DocumentValidationError as exc:
                    st.session_state["upload_error"] = str(exc)

    if st.session_state.get("upload_error"):
        st.error(st.session_state["upload_error"])

    pages = st.session_state.get("uploaded_pages")
    if pages:
        fname = st.session_state.get("uploaded_filename", "document")
        raw_bytes = st.session_state.get("uploaded_bytes", b"")
        st.success(
            f"Ready: **{fname}** | {len(pages)} page(s) | {len(raw_bytes) / 1024.0:.1f} KB"
        )
        page_idx = 0
        if len(pages) > 1:
            page_idx = st.slider("Preview Page", 1, len(pages), 1) - 1
        img = pages[page_idx]
        st.image(
            img,
            caption=f"Original Document: {fname} (Page {page_idx + 1}/{len(pages)}, {img.shape[1]}x{img.shape[0]} px)",
            width="stretch",
        )
        st.info("Navigate to **OCR Processing** in the sidebar to run preprocessing, text detection, recognition, and table analysis.")


def _page_ocr_processing(model_status: ModelResolutionStatus) -> None:
    _render_header("Configure preprocessing, run DBNet + CRNN OCR, inspect regions & confidence")

    if not st.session_state.get("uploaded_bytes"):
        st.warning("No valid document loaded yet. Go to **Upload Document** first.")
        return

    fname = st.session_state["uploaded_filename"]
    file_bytes = st.session_state["uploaded_bytes"]
    device_info = get_compute_device(prefer_gpu=True)

    with st.container():
        st.markdown("#### Active Models & Runtime Status")
        _render_model_badge(model_status)
        st.caption(f"Detector: {model_status.det_note} | Recognizer: {model_status.reco_note}")

    c1, c2, c3, c4 = st.columns(4)
    apply_prep = c1.checkbox("Apply Image Preprocessing", value=True)
    nlm_h = c2.slider("Denoising Strength (h)", 2.0, 20.0, 6.0, step=1.0, disabled=not apply_prep)
    apply_ro = c3.checkbox("Reading-Order Correction", value=True)
    detect_tbl = c4.checkbox("Detect Table Regions", value=True)
    prefer_gpu = st.checkbox(
        f"Use GPU Acceleration ({device_info.device_name})",
        value=device_info.cuda_available,
        disabled=not device_info.cuda_available,
    )

    if st.button("Run OCR Pipeline", type="primary", width="stretch"):
        try:
            with st.spinner(f"Running OCR pipeline on {fname}..."):
                pipe = _get_cached_pipeline(
                    str(model_status.det_checkpoint_path or ""),
                    str(model_status.reco_checkpoint_path or ""),
                    prefer_gpu=prefer_gpu,
                    apply_reading_order=apply_ro,
                )
                session_out: OCRSessionOutput = run_ocr_session(
                    filename=fname,
                    file_bytes=file_bytes,
                    apply_preprocessing=apply_prep,
                    apply_reading_order=apply_ro,
                    detect_table_regions=detect_tbl,
                    nlm_h=nlm_h,
                    prefer_gpu=prefer_gpu,
                    model_status=model_status,
                    pipeline_instance=pipe,
                )
                st.session_state["ocr_output"] = session_out
                st.session_state.pop("ocr_error", None)
        except DocumentValidationError as exc:
            st.session_state["ocr_error"] = f"Document validation error: {exc}"
        except Exception as exc:
            st.session_state["ocr_error"] = f"OCR processing error: {exc}"

    if st.session_state.get("ocr_error"):
        st.error(st.session_state["ocr_error"])

    out: OCRSessionOutput | None = st.session_state.get("ocr_output")
    if out is not None and out.filename == fname:
        st.markdown("#### Processing Telemetry")
        t1, t2, t3, t4, t5 = st.columns(5)
        t1.metric("Total Time", f"{out.timings_sec['total']:.2f} s")
        t2.metric("OCR Inference", f"{out.timings_sec['ocr_inference']:.2f} s")
        t3.metric("Recognized Words", str(out.total_words))
        t4.metric("Mean Confidence", f"{out.mean_confidence * 100:.1f}%")
        t5.metric("Tables Detected", str(out.total_tables))

        st.caption(
            f"Timing breakdown — Validation & Load: {out.timings_sec['validation_load']:.3f}s | "
            f"Preprocessing: {out.timings_sec['preprocessing']:.3f}s | "
            f"OCR Inference: {out.timings_sec['ocr_inference']:.3f}s | "
            f"Tables & Export: {out.timings_sec['postprocessing_export']:.3f}s"
        )

        page_idx = 0
        if len(out.page_artifacts) > 1:
            page_idx = st.slider("Inspect Page Visuals", 1, len(out.page_artifacts), 1) - 1
        art = out.page_artifacts[page_idx]
        ocr_page = out.doc_result.pages[page_idx]

        col_orig, col_prep, col_det = st.columns(3)
        col_orig.image(art.original_rgb, caption=f"Original (Page {art.page_number})", width="stretch")
        col_prep.image(
            art.preprocessed_rgb,
            caption=f"Preprocessed ({'skew ' + f'{art.skew_angle_deg:.2f}°' if out.doc_result.preprocessed else 'bypassed'})",
            width="stretch",
        )
        col_det.image(
            art.overlay_rgb,
            caption=f"Detections: {len(ocr_page.ordered_words)} words, {len(art.tables)} table(s)",
            width="stretch",
        )

        st.success("Processing finished! Inspect full text, confidence scores, and downloads on **Extracted Results**.")


def _page_extracted_results() -> None:
    _render_header("View extracted text, per-word confidence scores, tables & download formats")

    out: OCRSessionOutput | None = st.session_state.get("ocr_output")
    if out is None:
        st.info("No OCR output available yet. Process a document on **OCR Processing** first.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Document", out.filename)
    k2.metric("Recognized Words", str(out.total_words))
    k3.metric("Mean Confidence", f"{out.mean_confidence * 100:.2f}%")
    k4.metric("Processing Time", f"{out.timings_sec['total']:.2f} s")

    # Download options
    st.markdown("### Export & Download Results")
    stem = Path(out.filename).stem or "document"
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download TXT",
        data=out.txt_bytes,
        file_name=f"{stem}_ocr.txt",
        mime="text/plain",
        width="stretch",
    )
    d2.download_button(
        "Download JSON",
        data=out.json_bytes,
        file_name=f"{stem}_ocr.json",
        mime="application/json",
        width="stretch",
    )
    d3.download_button(
        "Download Searchable PDF",
        data=out.pdf_bytes,
        file_name=f"{stem}_searchable.pdf",
        mime="application/pdf",
        width="stretch",
    )

    tab_text, tab_conf, tab_tables = st.tabs(
        ["Extracted Text", "Word Confidence Scores", "Detected Table Regions"]
    )

    with tab_text:
        view_mode = st.radio(
            "Text Ordering View",
            ["Corrected Reading Order", "Original OCR Order"],
            horizontal=True,
        )
        displayed_text = (
            out.doc_result.corrected_full_text
            if view_mode == "Corrected Reading Order"
            else out.doc_result.original_full_text
        )
        st.text_area("Recognized Document Text", value=displayed_text, height=340)

    with tab_conf:
        if out.confidence_rows:
            df_words = pd.DataFrame(out.confidence_rows)
            min_conf_filter = st.slider("Filter words with confidence <=", 0.0, 1.0, 1.0, 0.05)
            filtered = df_words[df_words["Confidence"] <= min_conf_filter]
            st.caption(f"Showing {len(filtered)} of {len(df_words)} recognized words.")
            st.dataframe(filtered, width="stretch", height=300)

            fig, ax = plt.subplots(figsize=(8, 3.0))
            ax.hist(df_words["Confidence"], bins=20, range=(0.0, 1.0), color="#2b6cb0", edgecolor="white")
            ax.set_title("Word Recognition Confidence Distribution", fontweight="bold")
            ax.set_xlabel("Confidence Score")
            ax.set_ylabel("Word Count")
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
        else:
            st.warning("No words were detected in this document.")

    with tab_tables:
        table_rows: List[Dict[str, Any]] = []
        for art in out.page_artifacts:
            for tbl in art.tables:
                table_rows.append(
                    {
                        "Page": art.page_number,
                        "Table ID": tbl.table_id,
                        "BBox (px)": str(list(tbl.bbox_px)),
                        "Grid Lines (H x V)": f"{tbl.horizontal_line_count} x {tbl.vertical_line_count}",
                        "Intersections": tbl.intersections,
                        "Confidence": round(tbl.confidence, 4),
                    }
                )
        if table_rows:
            st.dataframe(pd.DataFrame(table_rows), width="stretch")
        else:
            st.info("No bordered tables detected on the processed pages.")


def _page_evaluation_metrics() -> None:
    _render_header("Quantitative Evaluation Dashboard — Real Pretrained vs. Fine-Tuned Metrics")

    eval_data = load_real_evaluation_metrics()
    w6 = eval_data.get("week6") or {}
    w8 = eval_data.get("week8") or {}
    w9 = eval_data.get("week9") or {}

    if not w6 and not w8 and not w9:
        st.warning("Saved Week 6/8/9 evaluation outputs were not found under outputs/.")
        return

    w6_agg = w6.get("aggregate_metrics") or {}
    pre_det = w8.get("pretrained_eval") or {}
    ft_det = w8.get("finetuned_eval") or {}
    pre_rec = w9.get("pretrained_val_eval") or {}
    ft_rec = w9.get("finetuned_val_eval") or {}

    st.markdown("### Key Evaluation Metrics (Validation Benchmarks)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Recognition CER (CRNN)",
        f"{ft_rec.get('cer', 0.0):.4f}",
        delta=f"{ft_rec.get('cer', 0.0) - pre_rec.get('cer', 0.0):+.4f} vs pretrained",
        delta_color="inverse",
    )
    m2.metric(
        "Recognition WER (CRNN)",
        f"{ft_rec.get('wer', 0.0):.4f}",
        delta=f"{ft_rec.get('wer', 0.0) - pre_rec.get('wer', 0.0):+.4f} vs pretrained",
        delta_color="inverse",
    )
    m3.metric(
        "Detection Precision (Pretrained DBNet)",
        f"{pre_det.get('precision', w6_agg.get('micro_precision', 0.0)):.4f}",
        help=f"Fine-Tuned DBNet (5 epochs): {ft_det.get('precision', 0.0):.4f}",
    )
    m4.metric(
        "Detection Recall (Pretrained DBNet)",
        f"{pre_det.get('recall', w6_agg.get('micro_recall', 0.0)):.4f}",
        help=f"Fine-Tuned DBNet (5 epochs): {ft_det.get('recall', 0.0):.4f}",
    )
    m5.metric(
        "Detection F1 Score (Pretrained DBNet)",
        f"{pre_det.get('f1', w6_agg.get('micro_f1', 0.0)):.4f}",
        help=f"Fine-Tuned DBNet (5 epochs): {ft_det.get('f1', 0.0):.4f}",
    )

    st.markdown("### Pretrained vs. Fine-Tuned Model Comparison")
    fig = build_evaluation_comparison_figure(eval_data)
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

    summary_rows = [
        {
            "Task": "Detection (db_resnet50, 34 Val Docs)",
            "Model": "Pretrained DBNet",
            "CER": "—",
            "WER": "—",
            "Precision": f"{pre_det.get('precision', 0.0):.4f}",
            "Recall": f"{pre_det.get('recall', 0.0):.4f}",
            "F1 Score": f"{pre_det.get('f1', 0.0):.4f}",
        },
        {
            "Task": "Detection (db_resnet50, 34 Val Docs)",
            "Model": "Fine-Tuned DBNet (5 epochs)",
            "CER": "—",
            "WER": "—",
            "Precision": f"{ft_det.get('precision', 0.0):.4f}",
            "Recall": f"{ft_det.get('recall', 0.0):.4f}",
            "F1 Score": f"{ft_det.get('f1', 0.0):.4f}",
        },
        {
            "Task": "Recognition (crnn_vgg16_bn, 5,040 Val Crops)",
            "Model": "Pretrained CRNN",
            "CER": f"{pre_rec.get('cer', 0.0):.4f}",
            "WER": f"{pre_rec.get('wer', 0.0):.4f}",
            "Precision": "—",
            "Recall": "—",
            "F1 Score": f"Acc {pre_rec.get('recognition_accuracy', 0.0)*100:.2f}%",
        },
        {
            "Task": "Recognition (crnn_vgg16_bn, 5,040 Val Crops)",
            "Model": "Fine-Tuned CRNN (2 epochs)",
            "CER": f"{ft_rec.get('cer', 0.0):.4f}",
            "WER": f"{ft_rec.get('wer', 0.0):.4f}",
            "Precision": "—",
            "Recall": "—",
            "F1 Score": f"Acc {ft_rec.get('recognition_accuracy', 0.0)*100:.2f}%",
        },
        {
            "Task": "End-to-End Baseline (34 Val Docs, Week 6)",
            "Model": "Pretrained docTR Pipeline",
            "CER": f"{w6_agg.get('mean_page_cer', 0.0):.4f}",
            "WER": f"{w6_agg.get('mean_page_wer', 0.0):.4f}",
            "Precision": f"{w6_agg.get('micro_precision', 0.0):.4f}",
            "Recall": f"{w6_agg.get('micro_recall', 0.0):.4f}",
            "F1 Score": f"{w6_agg.get('micro_f1', 0.0):.4f}",
        },
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch")

    st.markdown("### Saved Training & Evaluation Experiment Charts")
    t_det, t_rec, t_base = st.tabs(
        ["Week 8 DBNet Training", "Week 9 CRNN Fine-Tuning", "Week 6 Baseline Charts"]
    )
    with t_det:
        cols = st.columns(2)
        p1 = OUTPUT_DIR / "week8" / "training_loss_curve.png"
        p2 = OUTPUT_DIR / "week8" / "pretrained_vs_finetuned_f1.png"
        if p1.exists():
            cols[0].image(str(p1), caption="DBNet Training Loss Curve", width="stretch")
        if p2.exists():
            cols[1].image(str(p2), caption="DBNet Pretrained vs Fine-Tuned F1", width="stretch")
    with t_rec:
        cols = st.columns(2)
        r1 = OUTPUT_DIR / "week9" / "cer_comparison.png"
        r2 = OUTPUT_DIR / "week9" / "wer_comparison.png"
        if r1.exists():
            cols[0].image(str(r1), caption="Recognition CER Comparison", width="stretch")
        if r2.exists():
            cols[1].image(str(r2), caption="Recognition WER Comparison", width="stretch")
        w9_csv = OUTPUT_DIR / "week9" / "recognition_comparison.csv"
        if w9_csv.exists():
            st.dataframe(pd.read_csv(w9_csv), width="stretch")
    with t_base:
        cols = st.columns(2)
        b1 = OUTPUT_DIR / "week6" / "cer_chart.png"
        b2 = OUTPUT_DIR / "week6" / "precision_recall_chart.png"
        if b1.exists():
            cols[0].image(str(b1), caption="Baseline Per-Document CER (Week 6)", width="stretch")
        if b2.exists():
            cols[1].image(str(b2), caption="Baseline Precision & Recall (Week 6)", width="stretch")


def _page_about_project(model_status: ModelResolutionStatus) -> None:
    _render_header("Project Architecture, Stack, Model Provenance & System Limitations")

    st.markdown(
        """
        ### Printed Document OCR System (Deep Learning + docTR)
        Built step-by-step across Weeks 1–12 using **PyTorch**, **python-doctr**, **OpenCV**, **ReportLab**, **PyPDFium2**, and **Streamlit**.

        | Stage | Implementation | Module |
        | :--- | :--- | :--- |
        | **Preprocessing** | Grayscale, OpenCV NLM denoising, Gaussian blur, Otsu/Adaptive thresholding, deskewing | `src/preprocessing.py` |
        | **Text Detection** | Pretrained & Fine-Tuned DBNet (`db_resnet50`) | `src/detection.py`, `src/train_detection.py` |
        | **Text Recognition** | Pretrained & Fine-Tuned CRNN (`crnn_vgg16_bn`) | `src/recognition.py`, `src/recognition_trainer.py` |
        | **Dataset & Metrics** | 200 FUNSD/Invoice docs, 80:20 split, CER/WER/IoU/Precision/Recall/F1 | `src/metrics.py`, `src/dataset_converter.py` |
        | **Custom Pipeline** | Integrated detector + recognizer + XY-cut reading-order correction | `src/pipeline.py` |
        | **Post-Processing** | Morphological table detection, Searchable PDF, JSON & hOCR exports | `src/table_detector.py`, `src/searchable_pdf.py`, `src/output_exporter.py` |
        | **Web Dashboard** | Interactive Streamlit dashboard with input validation & real metrics | `main.py`, `src/app_backend.py` |
        """
    )

    st.markdown("### Active Checkpoint Diagnostics")
    st.write(f"- **Detector:** `{model_status.det_label}` — {model_status.det_note}")
    st.write(f"- **Recognizer:** `{model_status.reco_label}` — {model_status.reco_note}")

    st.markdown("### Documented System Limitations")
    for item in [*READING_ORDER_LIMITATIONS, *WEEK11_LIMITATIONS]:
        st.write(f"- {item}")


def render_app() -> None:
    """Render the multi-page Printed Document OCR System Streamlit dashboard."""
    ensure_project_directories()
    _inject_styles()
    model_status = _get_cached_model_status()

    with st.sidebar:
        st.markdown("## Printed Document OCR")
        selected_page = st.radio("Navigation", NAV_ITEMS, index=0)
        st.divider()
        st.markdown("**Active Models**")
        _render_model_badge(model_status)
        if st.session_state.get("uploaded_filename"):
            st.divider()
            st.caption(f"Loaded file: `{st.session_state['uploaded_filename']}`")

    if selected_page == "Home":
        _page_home(model_status)
    elif selected_page == "Upload Document":
        _page_upload_document()
    elif selected_page == "OCR Processing":
        _page_ocr_processing(model_status)
    elif selected_page == "Extracted Results":
        _page_extracted_results()
    elif selected_page == "Evaluation Metrics":
        _page_evaluation_metrics()
    elif selected_page == "About Project":
        _page_about_project(model_status)


render_app()
