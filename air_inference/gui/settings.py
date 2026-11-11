"""Compact inference settings editor with persistent JSON storage."""

from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, List, Tuple

from air_inference.config.defaults import default_configuration
from air_inference.config.manager import save_json_atomic
<<<<<<< HEAD
=======
from air_core.gui.appearance import select_appearance
from air_core.gui.style import apply_ttk_theme
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)


class InferenceSettingsDialog:
    """Edit practical inference settings without exposing internal state."""

    FIELDS: List[Tuple[Tuple[str, ...], str, str]] = [
<<<<<<< HEAD
=======
        (("appearance", "mode"), "Appearance", "choice"),
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        (("application", "recursive"), "Recursive input search", "bool"),
        (("application", "resume"), "Resume interrupted run", "bool"),
        (("application", "skip_existing"), "Skip existing outputs", "bool"),
        (("application", "create_confidence_maps"), "Save confidence TIFFs", "bool"),
        (("application", "create_preview_png"), "Save preview PNGs", "bool"),
        (("application", "create_summary_graphs"), "Save summary graphs", "bool"),
        (("model_selection", "selection_profile"), "Model selection profile", "str"),
        (
            ("model_selection", "network_compatibility"),
            "Network compatibility policy",
            "str",
        ),
        (("hardware", "use_amp"), "Use mixed precision", "bool"),
        (("hardware", "allow_tf32"), "Allow TF32", "bool"),
        (("hardware", "batch_per_gpu"), "Fallback batch per GPU", "int"),
        (("hardware", "auto_batch", "enabled"), "Automatic batch probing", "bool"),
        (("hardware", "auto_batch", "maximum_per_gpu"), "Maximum batch per GPU", "int"),
        (("inference", "tile_size"), "Tile size", "int"),
        (("inference", "overlap"), "Tile overlap", "int"),
        (("inference", "normalization_source"), "Normalization source", "str"),
        (("inference", "normalization"), "Override normalization", "str"),
        (("inference", "percentile_low"), "Lower percentile", "float"),
        (("inference", "percentile_high"), "Upper percentile", "float"),
        (("preview", "heatmap_alpha"), "Confidence overlay opacity", "float"),
        (("preview", "heatmap_colormap"), "Confidence colormap", "str"),
        (("provenance", "create_run_manifest"), "Save run manifest", "bool"),
        (("provenance", "hash_input_files"), "Hash input files", "bool"),
        (("provenance", "hash_output_files"), "Hash output files", "bool"),
    ]

    def __init__(
        self,
        parent: Any,
        configuration: Dict[str, Any],
        parameter_file: str,
        on_saved: Callable[[Dict[str, Any]], None],
    ) -> None:
        import tkinter as tk
        from tkinter import messagebox, ttk

        self.tk = tk
        self.ttk = ttk
        self.messagebox = messagebox
        self.configuration = copy.deepcopy(configuration)
        self.parameter_file = parameter_file
        self.on_saved = on_saved
        self.window = tk.Toplevel(parent)
        self.window.title("Inference settings")
        self.window.geometry("760x650")
        self.window.minsize(640, 480)
        self.window.configure(background=configuration["colors"]["background"])
<<<<<<< HEAD
=======
        apply_ttk_theme(self.window, self.configuration)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        self.window.transient(parent)
        self.variables: Dict[Tuple[str, ...], Any] = {}
        self._build()

    @staticmethod
    def _get(mapping: Dict[str, Any], path: Tuple[str, ...]) -> Any:
        current: Any = mapping
        for key in path:
            current = current[key]
        return current

    @staticmethod
    def _set(mapping: Dict[str, Any], path: Tuple[str, ...], value: Any) -> None:
        current: Any = mapping
        for key in path[:-1]:
            current = current[key]
        current[path[-1]] = value

    def _build(self) -> None:
        outer = self.ttk.Frame(self.window, padding=14)
        outer.pack(fill="both", expand=True)
        header = self.ttk.Frame(outer, style="Header.TFrame", padding=12)
        header.pack(fill="x", pady=(0, 10))
        self.ttk.Label(
            header,
            text="Inference settings",
            style="CompactTitle.TLabel",
        ).pack(anchor="w")
        self.ttk.Label(
            header,
            text="Changes are stored in config/inference_parameters.json.",
            style="CompactSub.TLabel",
        ).pack(anchor="w")
        canvas = self.tk.Canvas(
            outer,
            background=self.configuration["colors"]["panel"],
            highlightthickness=0,
        )
        scrollbar = self.ttk.Scrollbar(
            outer,
            orient="vertical",
            command=canvas.yview,
        )
        content = self.ttk.Frame(canvas, style="Card.TFrame", padding=12)
        content.columnconfigure(1, weight=1)
        window_id = canvas.create_window((0, 0), window=content, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def update_scroll(_event: Any = None) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfigure(window_id, width=canvas.winfo_width())

        content.bind("<Configure>", update_scroll)
        canvas.bind("<Configure>", update_scroll)
        defaults = default_configuration()
<<<<<<< HEAD
        for row, (path, label, field_type) in enumerate(self.FIELDS):
=======
        self.ttk.Label(
            content, text="Colors", style="InfoValue.TLabel"
        ).grid(row=0, column=0, sticky="w", pady=(0, 8))
        for row, (path, label, field_type) in enumerate(self.FIELDS, 1):
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            self.ttk.Label(content, text=label, style="Card.TLabel").grid(
                row=row,
                column=0,
                sticky="w",
                padx=(0, 12),
                pady=5,
            )
            value = self._get(self.configuration, path)
            if field_type == "bool":
                variable = self.tk.BooleanVar(value=bool(value))
                widget = self.ttk.Checkbutton(content, variable=variable)
<<<<<<< HEAD
=======
            elif field_type == "choice":
                variable = self.tk.StringVar(value=str(value))
                widget = self.ttk.Combobox(
                    content, textvariable=variable, state="readonly",
                    values=("system", "dark", "bright"),
                )
                widget.bind(
                    "<<ComboboxSelected>>",
                    lambda _event: self._preview_appearance(canvas),
                )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            else:
                variable = self.tk.StringVar(value=str(value))
                widget = self.ttk.Entry(content, textvariable=variable)
            widget.grid(row=row, column=1, sticky="ew", pady=5)
            default = self._get(defaults, path)
            self.ttk.Label(
                content,
                text=f"Default: {default}",
                style="InfoName.TLabel",
            ).grid(row=row, column=2, sticky="w", padx=(12, 0), pady=5)
            self.variables[path] = (variable, field_type)
        actions = self.ttk.Frame(self.window, padding=12)
        actions.pack(fill="x")
        self.ttk.Button(
            actions,
            text="Cancel",
            command=self.window.destroy,
        ).pack(side="right")
        self.ttk.Button(
            actions,
            text="Save",
            style="Accent.TButton",
            command=self._save,
        ).pack(side="right", padx=(0, 8))

<<<<<<< HEAD
=======
    def _preview_appearance(self, canvas: Any) -> None:
        mode_var, _ = self.variables[("appearance", "mode")]
        select_appearance(self.configuration, str(mode_var.get()))
        apply_ttk_theme(self.window, self.configuration)
        canvas.configure(
            background=self.configuration["colors"]["panel"]
        )

>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    def _save(self) -> None:
        try:
            for path, (variable, field_type) in self.variables.items():
                raw = variable.get()
<<<<<<< HEAD
=======
                if field_type == "choice":
                    select_appearance(self.configuration, str(raw))
                    continue
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
                if field_type == "bool":
                    value = bool(raw)
                elif field_type == "int":
                    value = int(raw)
                elif field_type == "float":
                    value = float(raw)
                else:
                    value = str(raw)
                self._set(self.configuration, path, value)
            save_json_atomic(self.parameter_file, self.configuration)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self.messagebox.showerror(
                "Invalid setting",
                str(exc),
                parent=self.window,
            )
            return
        self.on_saved(copy.deepcopy(self.configuration))
        self.window.destroy()
