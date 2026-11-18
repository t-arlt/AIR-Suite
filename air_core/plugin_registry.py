"""Safe plug-in discovery and dynamic importing."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class PluginRecord:
    """Metadata for one generator, network or loss plug-in."""

    kind: str
    name: str
    display_name: str
    version: str
    tasks: Tuple[str, ...]
    description: str
    path: str
    file_hash: str

    @property
    def label(self) -> str:
        """Return a human-readable list label."""
        return f"{self.display_name}  ·  {os.path.basename(self.path)}"

    def supports(self, task: str) -> bool:
        """Return whether the plug-in declares support for a task."""
        return task in self.tasks

    def to_dict(self) -> Dict[str, Any]:
        """Return a multiprocessing-safe dictionary."""
        return {
            "kind": self.kind,
            "name": self.name,
            "display_name": self.display_name,
            "version": self.version,
            "tasks": list(self.tasks),
            "description": self.description,
            "path": self.path,
            "file_hash": self.file_hash,
        }

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "PluginRecord":
        """Rebuild a plug-in record from a queue/process payload."""
        return cls(
            kind=str(value["kind"]),
            name=str(value["name"]),
            display_name=str(value["display_name"]),
            version=str(value.get("version", "")),
            tasks=tuple(str(item) for item in value.get("tasks", [])),
            description=str(value.get("description", "")),
            path=os.path.abspath(str(value["path"])),
            file_hash=str(value.get("file_hash", "")),
        )


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _literal_plugin_info(path: str) -> Dict[str, Any]:
    """Read a literal ``PLUGIN_INFO`` assignment without importing a file."""
    with open(path, "r", encoding="utf-8") as handle:
        source = handle.read()
    tree = ast.parse(source, filename=path)
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            target = node.target
            value = node.value
        elif isinstance(node, ast.Assign):
            target = node.targets[0] if len(node.targets) == 1 else None
            value = node.value
        else:
            continue
        if isinstance(target, ast.Name) and target.id == "PLUGIN_INFO":
            result = ast.literal_eval(value)
            if not isinstance(result, dict):
                raise TypeError("PLUGIN_INFO must be a dictionary.")
            return result
    raise ValueError("PLUGIN_INFO was not found.")


def _record_from_file(kind: str, path: str) -> PluginRecord:
    info = _literal_plugin_info(path)
    name = str(info.get("name", "")).strip()
    tasks = tuple(str(item) for item in info.get("tasks", []))
    if not name:
        raise ValueError("PLUGIN_INFO.name is empty.")
    if not tasks:
        raise ValueError("PLUGIN_INFO.tasks is empty.")
    return PluginRecord(
        kind=kind,
        name=name,
        display_name=str(info.get("display_name", name)),
        version=str(info.get("version", "")),
        tasks=tasks,
        description=str(info.get("description", "")),
        path=os.path.abspath(path),
        file_hash=_hash_file(path),
    )


def _candidate_files(
    roots: Sequence[str],
    pattern: str,
) -> Iterable[str]:
    seen = set()
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for path in Path(root).rglob(pattern):
            if "__pycache__" in path.parts or path.name.startswith("_"):
                continue
            absolute = os.path.abspath(str(path))
            if absolute not in seen:
                seen.add(absolute)
                yield absolute


def discover_plugins(
    roots: Sequence[str],
    pattern: str,
    kind: str,
) -> Tuple[List[PluginRecord], List[str]]:
    """Discover all matching plug-ins recursively without importing them."""
    records: List[PluginRecord] = []
    errors: List[str] = []
    for path in sorted(_candidate_files(roots, pattern)):
        try:
            records.append(_record_from_file(kind, path))
        except Exception as exc:
            errors.append(
                f"{os.path.basename(path)}: {type(exc).__name__}: {exc}"
            )
    unique: Dict[str, PluginRecord] = {}
    for record in records:
        if record.name in unique:
            errors.append(
                f"Duplicate plug-in name '{record.name}': "
                f"{os.path.basename(record.path)}"
            )
            continue
        unique[record.name] = record
    return sorted(unique.values(), key=lambda item: item.display_name), errors


def discover_all_plugins(
    roots: Sequence[str],
) -> Tuple[
    List[PluginRecord],
    List[PluginRecord],
    List[PluginRecord],
    List[str],
]:
    """Discover ``gen_*.py``, ``net_*.py`` and ``loss_*.py`` plug-ins."""
    generators, generator_errors = discover_plugins(
        roots,
        "gen_*.py",
        "generator",
    )
    networks, network_errors = discover_plugins(
        roots,
        "net_*.py",
        "network",
    )
    losses, loss_errors = discover_plugins(
        roots,
        "loss_*.py",
        "loss",
    )
    errors = generator_errors + network_errors + loss_errors
    return generators, networks, losses, errors


def import_plugin_module(path: str, prefix: str = "air_plugin") -> Any:
    """Import a plug-in from an absolute file path."""
    absolute = os.path.abspath(path)
    digest = hashlib.sha1(absolute.encode("utf-8")).hexdigest()[:12]
    module_name = f"{prefix}_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, absolute)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create an import spec: {absolute}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        # Load from current source, not a potentially stale timestamp-based
        # __pycache__ entry. Required for reliable same-session plug-in reload.
        source = spec.loader.get_source(module_name)
        if source is None:
            spec.loader.exec_module(module)
        else:
            exec(compile(source, absolute, "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def _default_parameters(record: PluginRecord, prefix: str) -> Dict[str, Any]:
    module = import_plugin_module(record.path, prefix)
    function = getattr(module, "get_default_parameters", None)
    if not callable(function):
        return {}
    defaults = function()
    if not isinstance(defaults, dict):
        raise TypeError("get_default_parameters() must return a dictionary.")
    return defaults


def generator_default_parameters(record: PluginRecord) -> Dict[str, Any]:
    """Import a CPU generator plug-in and obtain editable defaults."""
    return _default_parameters(record, "generator_defaults")


def loss_default_parameters(record: PluginRecord) -> Dict[str, Any]:
    """Import a loss plug-in and obtain editable defaults without CUDA."""
    return _default_parameters(record, "loss_defaults")


def validate_generator_contract(record: PluginRecord) -> None:
    """Validate the executable generator interface."""
    module = import_plugin_module(record.path, "generator_validate")
    generator_class = getattr(module, "Generator", None)
    if generator_class is None:
        raise ValueError("The Generator class is missing.")
    if not callable(getattr(generator_class, "generate_series", None)):
        raise ValueError("Generator.generate_series() is missing.")


def validate_network_contract(record: PluginRecord) -> None:
    """Validate a network plug-in in the current process when requested."""
    module = import_plugin_module(record.path, "network_validate")
    if not callable(getattr(module, "build_model", None)):
        raise ValueError("build_model() is missing.")


def validate_loss_contract(record: PluginRecord) -> None:
    """Validate the selectable loss-function interface."""
    module = import_plugin_module(record.path, "loss_validate")
    if not callable(getattr(module, "loss_per_sample", None)):
        raise ValueError("loss_per_sample() is missing.")
