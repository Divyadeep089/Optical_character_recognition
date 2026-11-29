"""Week 1 First Run: Pretrained docTR OCR (DBNet + CRNN) on JPG, PNG, or PDF documents."""

import argparse
from pathlib import Path
import sys

from demo.generate_sample_docs import ensure_sample_documents
from src.config import INPUT_DIR, OUTPUT_DIR
from src.ocr_baseline import run_week1_ocr


def build_parser() -> argparse.ArgumentParser:
    """Build CLI options for Week 1 OCR execution."""
    parser = argparse.ArgumentParser(
        description="Week 1: Run pretrained docTR OCR (db_resnet50 + crnn_vgg16_bn)."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=None,
        help="Path to input document (.jpg, .jpeg, .png, or .pdf). "
        "Defaults to a generated sample document in input_documents/.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory to write week1_output.json, week1_output.txt, and week1_visualization.png.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU execution even when CUDA GPU is available.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the matplotlib visualization interactively after saving.",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=60,
        help="Maximum word rows to print to the console (all words are always saved to files).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute Week 1 baseline OCR and print summary results."""
    parser = build_parser()
    args = parser.parse_args(argv)

    # Generate realistic sample JPG/PNG/PDF fixtures if user has not supplied a file
    samples = ensure_sample_documents(INPUT_DIR)
    input_path = args.input if args.input is not None else samples["png"]

    summary = run_week1_ocr(
        input_path=input_path,
        output_dir=args.output_dir,
        det_arch="db_resnet50",
        reco_arch="crnn_vgg16_bn",
        prefer_gpu=not args.cpu,
        show_visualization=args.show,
    )

    counts = summary["hierarchy_counts"]
    print("\n=== WEEK 1 OCR SUMMARY ===")
    print(f"Input Document : {summary['input_file']}")
    print(f"Model          : db_resnet50 (detection) + crnn_vgg16_bn (recognition)")
    print(f"Compute Device : {summary['device_info'].device_name} ({summary['device_info'].device_type})")
    print(
        f"Hierarchy      : {counts['pages']} Page(s) -> {counts['blocks']} Block(s) "
        f"-> {counts['lines']} Line(s) -> {counts['words']} Word(s)"
    )
    print(f"Mean Confidence: {summary['mean_confidence']:.4f}")

    print("\n=== EXTRACTED TEXT ===")
    print(summary["extracted_text"])

    print("\n=== WORD BOUNDING BOXES & CONFIDENCE SCORES ===")
    words = summary["word_records"]
    display_limit = min(len(words), max(1, args.max_words))
    for w in words[:display_limit]:
        print(
            f"  [P{w.page_idx + 1} B{w.block_idx + 1} L{w.line_idx + 1} W{w.word_idx + 1}] "
            f"{w.text:<22} | conf={w.confidence:.4f} | px_box={w.bbox_px}"
        )
    if len(words) > display_limit:
        print(f"  ... ({len(words) - display_limit} more words saved in {summary['txt_path'].name})")

    print("\n=== SAVED ARTIFACTS ===")
    print(f"JSON          : {summary['json_path']}")
    print(f"TXT           : {summary['txt_path']}")
    print(f"Visualization : {summary['viz_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
