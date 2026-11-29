"""Pretrained docTR OCR model loader and single-document smoke test (Week 5)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import doctr
from doctr.io import DocumentFile
from doctr.models import ocr_predictor
import torch

from src.config import ComputeDeviceInfo, get_compute_device
from src.logger import get_logger


logger = get_logger("doctr_model")


@dataclass
class DocTRSmokeTestResult:
    """Result from testing pretrained docTR inference on one sample document."""

    image_filename: str
    doctr_version: str
    det_arch: str
    reco_arch: str
    device: str
    pages_loaded: int
    words_detected: int
    mean_confidence: float


class PretrainedDocTRRunner:
    """Wrapper around pretrained docTR ocr_predictor (inference only, no fine-tuning)."""

    def __init__(
        self,
        det_arch: str = "db_resnet50",
        reco_arch: str = "crnn_vgg16_bn",
        prefer_gpu: bool = True,
    ) -> None:
        self.doctr_version = str(getattr(doctr, "__version__", "unknown"))
        self.det_arch = det_arch
        self.reco_arch = reco_arch
        self.device_info: ComputeDeviceInfo = get_compute_device(prefer_gpu=prefer_gpu)

        # Explicitly verify pretrained=True API compatibility
        self.predictor = ocr_predictor(
            det_arch=self.det_arch,
            reco_arch=self.reco_arch,
            pretrained=True,
        )
        self.predictor = self.predictor.to(torch.device(self.device_info.device_type))
        logger.info(
            "Initialized docTR v%s (%s + %s, pretrained=True) on %s",
            self.doctr_version,
            self.det_arch,
            self.reco_arch,
            self.device_info.device_name,
        )

    def predict_image_file(self, image_path: str | Path) -> Dict[str, Any]:
        """Load one image via docTR DocumentFile and return raw pages + exported dict."""
        path = Path(image_path)
        pages = DocumentFile.from_images(path)
        if not pages:
            raise ValueError(f"DocumentFile.from_images returned no pages for {path}")
        result = self.predictor(pages)
        exported = result.export()
        return {
            "pages": pages,
            "exported": exported,
            "rendered_text": result.render(),
        }

    def run_smoke_test(self, sample_image_path: str | Path) -> DocTRSmokeTestResult:
        """Verify end-to-end docTR inference on a single document before batch runs."""
        path = Path(sample_image_path)
        out = self.predict_image_file(path)
        pages = out["exported"].get("pages", [])
        words = [
            w
            for p in pages
            for b in p.get("blocks", [])
            for ln in b.get("lines", [])
            for w in ln.get("words", [])
        ]
        mean_conf = (
            sum(float(w.get("confidence", 0.0)) for w in words) / len(words)
            if words
            else 0.0
        )
        smoke = DocTRSmokeTestResult(
            image_filename=path.name,
            doctr_version=self.doctr_version,
            det_arch=self.det_arch,
            reco_arch=self.reco_arch,
            device=self.device_info.device_name,
            pages_loaded=len(pages),
            words_detected=len(words),
            mean_confidence=round(mean_conf, 4),
        )
        logger.info(
            "docTR smoke test passed on %s: %d words, mean_conf=%.4f",
            smoke.image_filename,
            smoke.words_detected,
            smoke.mean_confidence,
        )
        return smoke
