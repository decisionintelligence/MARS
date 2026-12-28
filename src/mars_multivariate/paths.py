"""Portable asset path resolution for the multivariate MARS pipeline.

Explicit CLI arguments always take precedence over environment variables and
project-relative defaults.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def project_root() -> Path:
    value = os.environ.get("MARS_PROJECT_ROOT")
    if value:
        return Path(value).expanduser()
    package_dir = Path(__file__).resolve().parent
    if package_dir.parent.name == "src":
        return package_dir.parent.parent
    return Path.cwd()


def data_dir() -> Path:
    return _env_path("MARS_DATA_DIR", project_root() / "assets" / "data")


def model_dir() -> Path:
    return _env_path("MARS_MODEL_DIR", project_root() / "assets" / "models")


def chatts_repo() -> Path:
    return _env_path("MARS_CHATTS_REPO", project_root() / "assets" / "ChatTS")


def actor_model_path() -> Path:
    return _env_path("QWEN_MODEL_PATH", model_dir() / "Qwen3.5-9B")


def critic_model_path() -> Path:
    return model_dir() / "ChatTS-8B"
