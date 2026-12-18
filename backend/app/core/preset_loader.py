"""Loads and validates all 10 typed YAML chatbot presets from presets/."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.core.config import get_settings
from app.schemas.presets import PresetDefinition, TenantBotConfig


@lru_cache(maxsize=4)
def load_presets_from_dir(presets_dir: Path) -> dict[str, PresetDefinition]:
    """Parse every *.yaml preset in presets_dir through strict Pydantic v2 validation."""
    if not presets_dir.exists() or not presets_dir.is_dir():
        raise FileNotFoundError(f"Presets directory not found: {presets_dir}")

    loaded: dict[str, PresetDefinition] = {}
    for yaml_path in sorted(presets_dir.glob("*.yaml")):
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        preset = PresetDefinition.model_validate(raw)
        if preset.preset_id in loaded:
            raise ValueError(f"Duplicate preset_id '{preset.preset_id}' in {yaml_path.name}")
        loaded[preset.preset_id] = preset
    return loaded


def list_presets(presets_dir: Path | None = None) -> list[PresetDefinition]:
    """Return all loaded presets sorted by preset_id (01..10)."""
    directory = presets_dir or get_settings().presets_dir
    return list(load_presets_from_dir(directory).values())


def get_preset(preset_id: str, presets_dir: Path | None = None) -> PresetDefinition:
    """Fetch a single validated preset by ID, raising KeyError if unknown."""
    directory = presets_dir or get_settings().presets_dir
    presets = load_presets_from_dir(directory)
    if preset_id not in presets:
        raise KeyError(f"Unknown preset_id '{preset_id}'. Available: {sorted(presets.keys())}")
    return presets[preset_id]


def build_bot_config(
    preset_id: str,
    capability_overrides: dict[str, bool] | None = None,
    presets_dir: Path | None = None,
) -> tuple[PresetDefinition, dict[str, Any]]:
    """Build a validated TenantBotConfig dict from a preset + optional capability toggles."""
    preset = get_preset(preset_id, presets_dir=presets_dir)
    config_data = preset.config.model_dump()
    if capability_overrides:
        config_data["capabilities"].update(capability_overrides)
    validated = TenantBotConfig.model_validate(config_data)
    return preset, validated.model_dump()
