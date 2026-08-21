"""Stable Python API for AIR Inference Studio & Batch Processor."""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from air_inference.config.manager import deep_merge, load_configuration
from air_inference.config.paths import default_parameter_file
from air_inference.controller import InferenceController, InferenceRunResult
from air_inference.model_registry import (
    ModelRecord,
    best_model,
    rank_models,
    scan_models,
)


@dataclass(frozen=True)
class ModelSelectionConfig:
    """Declarative model-selection request."""

    model_root: Optional[str] = None
    checkpoint: Optional[str] = None
    task: Optional[str] = None
    profile: str = "general"

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "ModelSelectionConfig":
        """Build from a JSON-compatible mapping."""
        return cls(
            model_root=value.get("model_root"),
            checkpoint=value.get("checkpoint"),
            task=value.get("task"),
            profile=str(value.get("profile", "general")),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible mapping."""
        return {
            "model_root": self.model_root,
            "checkpoint": self.checkpoint,
            "task": self.task,
            "profile": self.profile,
        }


@dataclass(frozen=True)
class InferenceConfig:
    """Complete reproducible folder-inference request."""

    input_root: str
    output_root: Optional[str] = None
    gpu_ids: Optional[Tuple[int, ...]] = None
    model: ModelSelectionConfig = field(
        default_factory=ModelSelectionConfig
    )
    parameter_file: Optional[str] = None
    settings_overrides: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "InferenceConfig":
        """Build from a run-configuration mapping."""
        model_value = value.get("model", {})
        if not isinstance(model_value, dict):
            model_value = {}
        gpu_value = value.get("gpu_ids")
        gpu_ids = (
            None
            if gpu_value is None
            else tuple(int(item) for item in gpu_value)
        )
        return cls(
            input_root=str(value.get("input_root", "")),
            output_root=(
                str(value["output_root"])
                if value.get("output_root")
                else None
            ),
            gpu_ids=gpu_ids,
            model=ModelSelectionConfig.from_dict(model_value),
            parameter_file=value.get("parameter_file"),
            settings_overrides=copy.deepcopy(
                value.get("settings_overrides", {})
            ),
        )

    @classmethod
    def from_json(cls, path: str) -> "InferenceConfig":
        """Load a complete run configuration from JSON."""
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        if not isinstance(value, dict):
            raise TypeError("Inference run configuration must be an object.")
        result = cls.from_dict(value)
        if not result.input_root:
            raise ValueError("input_root is required in a run configuration.")
        base = os.path.dirname(os.path.abspath(path))

        def resolve(candidate: Optional[str]) -> Optional[str]:
            if not candidate or os.path.isabs(candidate):
                return candidate
            return os.path.abspath(os.path.join(base, candidate))

        model = ModelSelectionConfig(
            model_root=resolve(result.model.model_root),
            checkpoint=resolve(result.model.checkpoint),
            task=result.model.task,
            profile=result.model.profile,
        )
        return cls(
            input_root=str(resolve(result.input_root)),
            output_root=resolve(result.output_root),
            gpu_ids=result.gpu_ids,
            model=model,
            parameter_file=resolve(result.parameter_file),
            settings_overrides=result.settings_overrides,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible mapping."""
        return {
            "input_root": self.input_root,
            "output_root": self.output_root,
            "gpu_ids": (
                None if self.gpu_ids is None else list(self.gpu_ids)
            ),
            "model": self.model.to_dict(),
            "parameter_file": self.parameter_file,
            "settings_overrides": copy.deepcopy(self.settings_overrides),
        }


@dataclass(frozen=True)
class PreviewResult:
    """Result of one isolated preview operation."""

    preview_path: str
    metrics: Dict[str, Any]


@dataclass(frozen=True)
class InferenceResult:
    """Public result object returned to Python callers."""

    output_root: str
    csv_path: str
    summary_png: str
    ranking_png: str
    run_manifest_path: str
    run_id: str
    processed: int
    skipped: int
    failed: int


class InferenceEngine:
    """One implementation shared by GUI, CLI and external Python code."""

    def __init__(
        self,
        parameter_file: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
        log: Callable[[str], None] = print,
        message_callback: Optional[Callable[[str, Any], None]] = None,
    ) -> None:
        self.parameter_file = parameter_file or default_parameter_file()
        configuration = load_configuration(self.parameter_file)
        self.configuration = (
            deep_merge(configuration, overrides)
            if overrides
            else configuration
        )
        self.log = log
        self.controller = InferenceController(
            self.configuration,
            log=log,
            message_callback=message_callback,
        )
        self.models: List[ModelRecord] = []

    def scan_models(
        self,
        model_root: str,
        selection_profile: Optional[str] = None,
    ) -> List[ModelRecord]:
        """Discover, validate and rank AIR Trainer checkpoints."""
        profile = selection_profile or str(
            self.configuration.get("model_selection", {}).get(
                "selection_profile",
                "general",
            )
        )
        records, errors = scan_models(
            model_root,
            selection_profile=profile,
        )
        for error in errors:
            self.log(f"Model scan warning: {error}")
        self.models = records
        return list(records)

    def rank_models(
        self,
        selection_profile: str,
        task: Optional[str] = None,
    ) -> List[ModelRecord]:
        """Re-rank already scanned models without re-reading checkpoints."""
        candidates = [
            record
            for record in self.models
            if task in (None, "all", record.task)
        ]
        return rank_models(candidates, selection_profile)

    def select_best_model(
        self,
        model_root: Optional[str] = None,
        task: Optional[str] = None,
        selection_profile: Optional[str] = None,
    ) -> ModelRecord:
        """Select the highest-scoring compatible checkpoint."""
        profile = selection_profile or str(
            self.configuration.get("model_selection", {}).get(
                "selection_profile",
                "general",
            )
        )
        if model_root is not None or not self.models:
            root = model_root or str(
                self.configuration["paths"].get("model_root", "")
            )
            if not root:
                raise ValueError("A model root is required.")
            self.scan_models(root, profile)
        compatible = [record for record in self.models if record.loadable]
        if task in (None, "all"):
            tasks = sorted({record.task for record in compatible})
            if len(tasks) > 1:
                raise ValueError(
                    "Multiple restoration tasks were found. Specify task "
                    f"from: {', '.join(tasks)}."
                )
        selected = best_model(self.models, task, profile)
        if selected is None:
            raise RuntimeError("No compatible AIR Trainer model was found.")
        return selected

    def find_checkpoint(
        self,
        checkpoint_path: str,
        selection_profile: Optional[str] = None,
    ) -> ModelRecord:
        """Return normalized metadata for one explicit checkpoint."""
        absolute = os.path.abspath(checkpoint_path)
        profile = selection_profile or "general"
        records = self.scan_models(os.path.dirname(absolute), profile)
        for record in records:
            if os.path.normcase(record.checkpoint_path) == os.path.normcase(
                absolute
            ):
                return record
        raise FileNotFoundError(
            f"Checkpoint could not be analyzed: {absolute}"
        )

    def preview(
        self,
        input_path: str,
        input_root: str,
        model: ModelRecord,
        gpu_ids: Optional[Sequence[int]] = None,
    ) -> PreviewResult:
        """Generate one preview in a disposable inference process."""
        row = self.controller.run_preview(
            model,
            input_path,
            input_root,
            self.resolve_gpu_ids(gpu_ids),
        )
        return PreviewResult(
            preview_path=str(row.get("preview_path", "")),
            metrics=dict(row),
        )

    def process_folder(
        self,
        input_root: str,
        model: Optional[ModelRecord] = None,
        model_root: Optional[str] = None,
        checkpoint: Optional[str] = None,
        task: Optional[str] = None,
        selection_profile: Optional[str] = None,
        output_root: Optional[str] = None,
        gpu_ids: Optional[Sequence[int]] = None,
    ) -> InferenceResult:
        """Apply one AIR model recursively to a folder of TIFF images."""
        profile = selection_profile or str(
            self.configuration.get("model_selection", {}).get(
                "selection_profile",
                "general",
            )
        )
        if model is None:
            if checkpoint:
                model = self.find_checkpoint(checkpoint, profile)
            else:
                model = self.select_best_model(
                    model_root,
                    task,
                    profile,
                )
        elif model.selection_profile != profile:
            ranked = rank_models([model], profile)
            model = ranked[0]
        result: InferenceRunResult = self.controller.process_folder(
            model,
            input_root,
            output_root,
            self.resolve_gpu_ids(gpu_ids),
            all_models=self.models,
        )
        return InferenceResult(
            output_root=result.output_root,
            csv_path=result.csv_path,
            summary_png=result.summary_png,
            ranking_png=result.ranking_png,
            run_manifest_path=result.run_manifest_path,
            run_id=result.run_id,
            processed=result.processed,
            skipped=result.skipped,
            failed=result.failed,
        )

    @staticmethod
    def resolve_gpu_ids(
        gpu_ids: Optional[Sequence[int]],
    ) -> Tuple[int, ...]:
        """Use all detected physical GPUs when no selection was supplied."""
        if gpu_ids is not None:
            return tuple(int(item) for item in gpu_ids)
        from air_core.system_metrics import available_gpu_descriptions

        return tuple(index for index, _name in available_gpu_descriptions())

    def run(self, config: InferenceConfig) -> InferenceResult:
        """Execute a formal run configuration through the same engine."""
        if config.settings_overrides:
            self.configuration = deep_merge(
                self.configuration,
                config.settings_overrides,
            )
            self.controller.configuration = self.configuration
        return self.process_folder(
            input_root=config.input_root,
            model_root=config.model.model_root,
            checkpoint=config.model.checkpoint,
            task=config.model.task,
            selection_profile=config.model.profile,
            output_root=config.output_root,
            gpu_ids=self.resolve_gpu_ids(config.gpu_ids),
        )

    def stop(self) -> None:
        """Request a controlled stop of the active inference worker."""
        self.controller.stop()


def run_inference(
    input_root: str,
    model_root: Optional[str] = None,
    checkpoint: Optional[str] = None,
    task: Optional[str] = None,
    selection_profile: str = "general",
    output_root: Optional[str] = None,
    gpu_ids: Optional[Sequence[int]] = None,
    parameter_file: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    log: Callable[[str], None] = print,
) -> InferenceResult:
    """Convenience function for use from another Python program."""
    engine = InferenceEngine(
        parameter_file=parameter_file,
        overrides=copy.deepcopy(overrides),
        log=log,
    )
    return engine.process_folder(
        input_root=input_root,
        model_root=model_root,
        checkpoint=checkpoint,
        task=task,
        selection_profile=selection_profile,
        output_root=output_root,
        gpu_ids=engine.resolve_gpu_ids(gpu_ids),
    )


def run_from_config(
    config: InferenceConfig,
    log: Callable[[str], None] = print,
) -> InferenceResult:
    """Run one fully declarative configuration from external Python."""
    engine = InferenceEngine(
        parameter_file=config.parameter_file,
        overrides=config.settings_overrides,
        log=log,
    )
    return engine.run(config)
