"""Environment inspection and docTR API compatibility verification (Week 1)."""

from dataclasses import dataclass, field
import importlib
import inspect
import platform
import sys
from typing import Any, Dict, List

from src.config import get_compute_device


REQUIRED_PACKAGES = (
    "torch",
    "torchvision",
    "doctr",
    "cv2",
    "numpy",
    "matplotlib",
    "PIL",
    "streamlit",
    "reportlab",
    "pypdfium2",
)


@dataclass
class EnvironmentReport:
    """Structured report of runtime versions, hardware, and docTR API checks."""

    python_version: str
    platform_info: str
    package_versions: Dict[str, str] = field(default_factory=dict)
    missing_packages: List[str] = field(default_factory=list)
    device_type: str = "cpu"
    device_name: str = "CPU"
    cuda_available: bool = False
    vram_gb: float | None = None
    doctr_api_checks: Dict[str, bool] = field(default_factory=dict)
    doctr_signatures: Dict[str, str] = field(default_factory=dict)

    @property
    def is_ready(self) -> bool:
        """Return True when all dependencies and docTR API symbols are verified."""
        return (
            not self.missing_packages
            and bool(self.doctr_api_checks)
            and all(self.doctr_api_checks.values())
        )


def _get_package_version(module_name: str) -> str | None:
    """Import a module and return its version string, or None if unavailable."""
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    return str(getattr(module, "__version__", "installed"))


def check_doctr_api() -> tuple[Dict[str, bool], Dict[str, str]]:
    """Verify required docTR classes, architectures, and dataset/API entry points."""
    checks: Dict[str, bool] = {}
    signatures: Dict[str, str] = {}

    targets: Dict[str, tuple[str, str]] = {
        "DocumentFile": ("doctr.io", "DocumentFile"),
        "ocr_predictor": ("doctr.models", "ocr_predictor"),
        "detection_predictor": ("doctr.models", "detection_predictor"),
        "recognition_predictor": ("doctr.models", "recognition_predictor"),
        "db_resnet50": ("doctr.models", "db_resnet50"),
        "db_mobilenet_v3_large": ("doctr.models", "db_mobilenet_v3_large"),
        "crnn_vgg16_bn": ("doctr.models", "crnn_vgg16_bn"),
        "crnn_mobilenet_v3_large": ("doctr.models", "crnn_mobilenet_v3_large"),
        "DetectionDataset": ("doctr.datasets", "DetectionDataset"),
        "RecognitionDataset": ("doctr.datasets", "RecognitionDataset"),
    }

    for label, (mod_path, attr_name) in targets.items():
        try:
            mod = importlib.import_module(mod_path)
            obj: Any = getattr(mod, attr_name)
            checks[label] = obj is not None
            try:
                signatures[label] = str(inspect.signature(obj))
            except (TypeError, ValueError):
                signatures[label] = "class/object"
        except Exception:
            checks[label] = False

    return checks, signatures


def collect_environment_report(prefer_gpu: bool = True) -> EnvironmentReport:
    """Inspect Python, packages, compute device, and docTR API compatibility."""
    report = EnvironmentReport(
        python_version=sys.version.split()[0],
        platform_info=platform.platform(),
    )

    for pkg in REQUIRED_PACKAGES:
        version = _get_package_version(pkg)
        if version is None:
            report.missing_packages.append(pkg)
        else:
            report.package_versions[pkg] = version

    if "torch" not in report.missing_packages:
        device_info = get_compute_device(prefer_gpu=prefer_gpu)
        report.device_type = device_info.device_type
        report.device_name = device_info.device_name
        report.cuda_available = device_info.cuda_available
        report.vram_gb = device_info.vram_gb

    if "doctr" not in report.missing_packages:
        checks, signatures = check_doctr_api()
        report.doctr_api_checks = checks
        report.doctr_signatures = signatures

    return report


def format_environment_report(report: EnvironmentReport) -> str:
    """Format an EnvironmentReport as human-readable diagnostic output."""
    lines = [
        "=== Environment & Compatibility Report ===",
        f"Python:   {report.python_version}",
        f"Platform: {report.platform_info}",
        f"Device:   {report.device_type.upper()} ({report.device_name})"
        + (f" [{report.vram_gb} GB VRAM]" if report.vram_gb else ""),
        f"CUDA:     {'Available' if report.cuda_available else 'Unavailable (CPU fallback active)'}",
        "",
        "Installed Packages:",
    ]

    for pkg, ver in report.package_versions.items():
        lines.append(f"  [OK] {pkg:<14} {ver}")
    for pkg in report.missing_packages:
        lines.append(f"  [MISSING] {pkg}")

    lines.append("")
    lines.append("docTR API Compatibility:")
    if not report.doctr_api_checks:
        lines.append("  [SKIP] docTR is not installed")
    else:
        for symbol, ok in report.doctr_api_checks.items():
            status = "OK" if ok else "FAIL"
            sig = report.doctr_signatures.get(symbol, "")
            lines.append(f"  [{status}] {symbol}{sig}")

    lines.append("")
    lines.append(f"Overall Status: {'READY' if report.is_ready else 'INCOMPLETE'}")
    return "\n".join(lines)
