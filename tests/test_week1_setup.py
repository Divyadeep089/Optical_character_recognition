"""Week 1 verification tests for project structure, config, logging, and docTR API."""

from pathlib import Path

from src.config import (
    REQUIRED_DIRECTORIES,
    ensure_project_directories,
    get_compute_device,
    get_project_paths,
)
from src.env_check import collect_environment_report
from src.logger import get_logger


def test_required_directories_exist() -> None:
    """All standard project directories should exist after initialization."""
    ensure_project_directories()
    for directory in REQUIRED_DIRECTORIES:
        assert directory.exists(), f"Missing directory: {directory}"
        assert directory.is_dir(), f"Expected directory: {directory}"


def test_project_paths_mapping() -> None:
    """Project path helper should return absolute paths inside the project root."""
    paths = get_project_paths()
    root = paths["project_root"]
    assert root.name == "printed_document_ocr_project"
    for name, path in paths.items():
        assert isinstance(path, Path), f"{name} is not a Path"
        assert path.is_absolute(), f"{name} should be absolute"


def test_compute_device_cpu_fallback() -> None:
    """Device selection must support explicit CPU fallback as well as auto mode."""
    cpu_info = get_compute_device(prefer_gpu=False)
    assert cpu_info.device_type == "cpu"
    assert cpu_info.device_name == "CPU"

    auto_info = get_compute_device(prefer_gpu=True)
    assert auto_info.device_type in {"cuda", "cpu"}


def test_logger_creation(tmp_path: Path) -> None:
    """Logger utility should write formatted logs to a file without raising errors."""
    log_file = tmp_path / "week1.log"
    logger = get_logger("test_week1_logger", log_file=log_file)
    logger.info("Week 1 logger operational")
    for handler in logger.handlers:
        handler.flush()
    assert log_file.exists()
    assert "Week 1 logger operational" in log_file.read_text(encoding="utf-8")


def test_environment_and_doctr_api_ready() -> None:
    """All required packages and docTR API symbols must be importable."""
    report = collect_environment_report(prefer_gpu=True)
    assert not report.missing_packages, f"Missing packages: {report.missing_packages}"
    assert report.doctr_api_checks, "docTR API checks did not run"
    failed = [name for name, ok in report.doctr_api_checks.items() if not ok]
    assert not failed, f"Failed docTR API checks: {failed}"
    assert report.is_ready
