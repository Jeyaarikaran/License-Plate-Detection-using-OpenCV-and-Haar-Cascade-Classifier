"""Configuration loading, path resolution, and parameter validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


REQUIRED_OUTPUT_SUBDIRS = (
    "grayscale",
    "preprocessed",
    "baseline_detected",
    "improved_detected",
    "cropped",
    "enhanced",
    "visualizations",
)


def resolve_project_root(start_path: Path | str | None = None) -> Path:
    """Resolve the project root directory containing config/detection_config.json."""
    candidate = Path(start_path).resolve() if start_path else Path.cwd().resolve()
    for base in (candidate, *candidate.parents):
        if (base / "config" / "detection_config.json").is_file():
            return base
    return candidate


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load and validate the JSON detection configuration file."""
    if config_path is None:
        root = resolve_project_root()
        resolved = root / "config" / "detection_config.json"
    else:
        resolved = Path(config_path).resolve()

    if not resolved.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {resolved}. "
            "Ensure you are running from the project root or pass an explicit path."
        )

    try:
        with resolved.open("r", encoding="utf-8") as fh:
            config: Dict[str, Any] = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in configuration file {resolved}: {exc}") from exc

    if "paths" not in config or "parameter_configurations" not in config:
        raise ValueError(
            f"Configuration file {resolved} is missing required top-level keys "
            "('paths', 'parameter_configurations')."
        )
    return config


def resolve_project_paths(config: Dict[str, Any], project_root: Path | str) -> Dict[str, Path]:
    """Resolve all configured relative paths against project_root."""
    root = Path(project_root).resolve()
    paths_cfg = config.get("paths", {})
    resolved: Dict[str, Path] = {"project_root": root}
    for key, rel_value in paths_cfg.items():
        if rel_value is None:
            continue
        p = Path(rel_value)
        resolved[key] = p if p.is_absolute() else (root / p).resolve()
    return resolved


def ensure_project_directories(paths: Dict[str, Path]) -> Dict[str, Path]:
    """Create required output, evaluation, and report directories automatically."""
    created: Dict[str, Path] = {}
    outputs_dir = paths.get("outputs_dir")
    if outputs_dir is not None:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        created["outputs_dir"] = outputs_dir
        for sub in REQUIRED_OUTPUT_SUBDIRS:
            sub_path = outputs_dir / sub
            sub_path.mkdir(parents=True, exist_ok=True)
            created[f"outputs_{sub}"] = sub_path

    for key in ("evaluation_dir", "reports_dir"):
        target = paths.get(key)
        if target is not None:
            target.mkdir(parents=True, exist_ok=True)
            created[key] = target

    return created


def validate_detection_params(
    scale_factor: float,
    min_neighbors: int,
    min_size: Iterable[int],
    max_size: Iterable[int] | None = None,
) -> Tuple[float, int, Tuple[int, int], Tuple[int, int] | None]:
    """Validate Haar Cascade detectMultiScale parameters and return normalized values."""
    sf = float(scale_factor)
    if sf <= 1.0 or sf > 2.5:
        raise ValueError(
            f"Invalid scale_factor={scale_factor}. Must satisfy 1.0 < scale_factor <= 2.5."
        )

    mn = int(min_neighbors)
    if mn < 0:
        raise ValueError(f"Invalid min_neighbors={min_neighbors}. Must be >= 0.")

    min_list = [int(v) for v in min_size]
    if len(min_list) != 2 or min_list[0] <= 0 or min_list[1] <= 0:
        raise ValueError(
            f"Invalid min_size={min_size}. Expected two positive integers (width, height)."
        )
    norm_min = (min_list[0], min_list[1])

    norm_max: Tuple[int, int] | None = None
    if max_size is not None:
        max_list = [int(v) for v in max_size]
        if len(max_list) != 2 or max_list[0] <= 0 or max_list[1] <= 0:
            raise ValueError(
                f"Invalid max_size={max_size}. Expected two positive integers (width, height)."
            )
        if max_list[0] < norm_min[0] or max_list[1] < norm_min[1]:
            raise ValueError(
                f"Invalid max_size={tuple(max_list)}: must be >= min_size={norm_min}."
            )
        norm_max = (max_list[0], max_list[1])

    return sf, mn, norm_min, norm_max
