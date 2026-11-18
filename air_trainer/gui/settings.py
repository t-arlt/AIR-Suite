"""Structured parameter editor with live color preview."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

from air_trainer.config.defaults import default_configuration
from air_core.gui.appearance import (
    select_appearance, remember_active_colors,
)
from air_trainer.config.manager import (
    get_nested,
    save_json_atomic,
    set_nested,
)
from air_trainer.config.schema import SECTION_LABELS, field_metadata, humanize
from air_trainer.core.plugin_registry import (
    PluginRecord,
    generator_default_parameters,
    loss_default_parameters,
)
from air_core.gui.widgets import ScrollableFrame


# Basic view is deliberately small; Full view still exposes every setting.
# Plug-in-specific fine tuning remains available in Full mode.
SIMPLE_PARAMETER_PATHS = {
    ("appearance", "mode"),
    ("application", "continuous_training"),
    ("application", "max_training_rounds"),
    ("application", "seed"),
    ("application", "default_data_mode"),
    ("hardware", "device_mode"),
    ("hardware", "use_amp"),
    ("hardware", "batch_per_gpu"),
    ("hardware", "auto_batch", "enabled"),
    ("hardware", "num_workers"),
    ("hardware", "num_workers_windows"),
    ("training", "learning_rate"),
    ("training", "weight_decay"),
    ("training", "patch_size"),
    ("training", "base_channels"),
    ("training", "epochs_per_round"),
    ("training", "new_series_per_round"),
    ("training", "validation_fraction"),
    ("training", "augmentation_strength"),
    ("training", "normalization"),
    ("training", "train_immediately_on_resume"),
    ("adaptive", "enabled"),
    ("adaptive", "dynamic_batch", "enabled"),
    ("adaptive", "training_budget", "samples_per_candidate"),
    ("adaptive", "difficulty", "enabled"),
    ("generator", "num_workers_gen"),
    ("generator", "queue_size"),
    ("preview", "save_validation_preview"),
    ("performance", "enabled"),
}


@dataclass
class FieldBinding:
    """Variable and metadata for one editable leaf value."""

    path: Tuple[str, ...]
    variable: Any
    widget_type: str
    swatch: Any = None


class SettingsDialog:
    """Minimal, searchable settings editor with instant color feedback."""

    def __init__(
        self,
        parent: Any,
        configuration: Dict[str, Any],
        parameter_path: str,
        generators: Sequence[PluginRecord],
        losses: Sequence[PluginRecord],
        on_live_theme: Callable[[Dict[str, Any]], None],
        on_saved: Callable[[Dict[str, Any]], None],
    ) -> None:
        import tkinter as tk
        from tkinter import colorchooser, messagebox, ttk

        self.tk = tk
        self.ttk = ttk
        self.colorchooser = colorchooser
        self.messagebox = messagebox
        self.parent = parent
        self.parameter_path = parameter_path
        self.original = copy.deepcopy(configuration)
        self.working = copy.deepcopy(configuration)
        self.on_live_theme = on_live_theme
        self.on_saved = on_saved
        self.generator_names = {
            record.name: record.display_name for record in generators
        }
        self.loss_records = list(losses)
        self.loss_names = {
            record.name: record.display_name for record in losses
        }
        self.loss_tasks = {
            record.name: tuple(record.tasks) for record in losses
        }
        self.defaults = default_configuration()
        for record in generators:
            try:
                values = generator_default_parameters(record)
            except Exception:
                values = {}
            self.defaults["generator"]["parameters"][record.name] = values
        for record in losses:
            try:
                values = loss_default_parameters(record)
            except Exception:
                values = {}
            self.defaults["loss"]["parameters"][record.name] = values
        self.bindings: Dict[Tuple[str, ...], FieldBinding] = {}
        self.category_paths = self._build_category_paths()
        self.window = tk.Toplevel(parent)
        self.window.title("Settings")
        self.window.geometry("1080x760")
        self.window.minsize(820, 560)
        self.window.transient(parent)
        self.window.protocol("WM_DELETE_WINDOW", self.cancel)
        self.search_var = tk.StringVar()
        self.category_var = tk.StringVar()
        # Default Full preserves the previous Settings experience.
        self.full_parameters_var = tk.BooleanVar(value=False)
        self._build()

    @staticmethod
    def _append_leaf_paths(
        categories: Dict[str, List[Tuple[str, ...]]],
        mapping: Dict[str, Any],
        prefix: Tuple[str, ...],
        category: str,
    ) -> None:
        """Append all leaf paths from one nested mapping."""
        for key, value in mapping.items():
            path = (*prefix, key)
            if isinstance(value, dict):
                SettingsDialog._append_leaf_paths(
                    categories,
                    value,
                    path,
                    category,
                )
            else:
                categories.setdefault(category, []).append(path)

    @staticmethod
    def _motion_generator_category(key: str) -> str:
        image_keys = {
            "prefix",
            "nx",
            "ny",
            "nt",
            "n_angles",
            "detector_count",
            "i0",
            "fbp_filter",
            "fbp_normalization",
            "output_dtype",
            "gt_reference_phase",
            "gt_inner_fraction",
            "minimum_slice_pixels",
            "poisson_noise",
        }
        motion_keys = {
            "move_amp_max",
            "scale_amp_max",
            "minimum_radius_for_motion",
            "move_exponential_scale",
            "scale_exponential_scale",
            "vibration_enabled",
            "vibration_max_pixels",
            "vibration_frequency_min",
            "vibration_frequency_max",
        }
        if key in image_keys:
            return "CT motion generator · Image parameters"
        if key in motion_keys:
            return "CT motion generator · Motion parameters"
        return "CT motion generator · Phantom parameters"

    @staticmethod
    def _denoising_generator_category(key: str) -> str:
        hot_pixel_keys = {
            "hot_pixel_enabled",
            "hot_pixel_probability",
            "hot_pixel_density_min",
            "hot_pixel_density_max",
            "hot_pixel_amplitude_min",
            "hot_pixel_amplitude_max",
        }
        noise_keys = {
            "white_noise_enabled",
            "white_noise_probability",
            "white_noise_std_min",
            "white_noise_std_max",
            "pink_noise_enabled",
            "pink_noise_probability",
            "pink_noise_std_min",
            "pink_noise_std_max",
            "pink_noise_exponent_min",
            "pink_noise_exponent_max",
            "noise_mask_sigma_threshold",
            "noise_mask_min_absolute",
        }
        if key in hot_pixel_keys:
            return "Denoising generator · Hot pixels"
        if key in noise_keys:
            return "Denoising generator · Noise types"
        return "Denoising generator · Object parameters"

    @staticmethod
    def _ring_generator_category(key: str) -> str:
        image_keys = {
            "prefix",
            "height",
            "width",
            "images_per_series_min",
            "images_per_series_max",
            "output_dtypes",
            "image_size_mode",
            "image_sizes",
            "include_2500_size",
        }
        ring_keys = {
            "adaptive_enabled",
            "focused_generation_probability",
            "focused_parameter_std_fraction",
            "ring_count",
            "ring_count_jitter",
            "ring_radius_min_percent",
            "ring_radius_max_percent",
            "ring_intensity_fraction",
            "ring_intensity_jitter_fraction",
            "ring_width_pixels",
            "ring_width_jitter_pixels",
            "ring_arc_span_degrees",
            "ring_full_circle_probability",
            "ring_angular_modulation",
            "ring_radial_wobble_pixels",
            "ring_polarity",
            "ring_dark_probability",
            "paired_band_probability",
            "paired_band_offset_pixels",
            "center_shift_enabled",
            "center_shift_max_pixels",
        }
        noise_keys = {
            "white_noise_enabled",
            "white_noise_std_min",
            "white_noise_std_max",
        }
        mask_keys = {
            "gt_mask_min_contrast",
            "gt_mask_percentile",
        }
        if key in image_keys:
            return "Ring-artifact generator · Image parameters"
        if key in ring_keys:
            return "Ring-artifact generator · Ring parameters"
        if key in noise_keys:
            return "Ring-artifact generator · Additional noise"
        if key in mask_keys:
            return "Ring-artifact generator · GT-mask parameters"
        return "Ring-artifact generator · Clean-object parameters"

    def _loss_supports_task(self, name: str, task: str) -> bool:
        """Return whether one loss plug-in supports the selected task."""
        return task in self.loss_tasks.get(name, ())

    def _build_category_paths(self) -> Dict[str, List[Tuple[str, ...]]]:
        """Build compact, task-oriented categories for all settings."""
        categories: Dict[str, List[Tuple[str, ...]]] = {
            "Colors": [("appearance", "mode")],
        }
        for section, value in self.working.items():
            if section in {"denoising_loss", "motion_loss", "appearance"}:
                continue
            if section == "adaptive":
                enabled = value.get("enabled")
                if enabled is not None:
                    categories.setdefault(
                        "Autonomous strategy · General",
                        [],
                    ).append(("adaptive", "enabled"))
                for key, child in value.items():
                    if key == "enabled":
                        continue
                    label = {
                        "dynamic_schedule": "Dynamic schedule",
                        "dynamic_batch": "Dynamic batch size",
                        "training_budget": "Training budget",
                        "patch_curriculum": "Patch curriculum",
                        "network_scaling": "Network scaling",
                        "network_tournament": "CNN tournament",
                        "difficulty": "Generator difficulty",
                        "replay": "Replay and dataset control",
                        "hyperparameters": "Hyperparameter search",
                    }.get(key, humanize(key))
                    self._append_leaf_paths(
                        categories,
                        child,
                        ("adaptive", key),
                        f"Autonomous strategy · {label}",
                    )
                continue
            if section == "generator":
                base = {
                    key: item
                    for key, item in value.items()
                    if key != "parameters"
                }
                self._append_leaf_paths(
                    categories,
                    base,
                    ("generator",),
                    "Producer and generator queue",
                )
                for plugin_name, plugin_values in value.get(
                    "parameters", {}
                ).items():
                    if not isinstance(plugin_values, dict):
                        continue
                    for key, item in plugin_values.items():
                        path = (
                            "generator",
                            "parameters",
                            plugin_name,
                            key,
                        )
                        if plugin_name == "motion_artifact_ct":
                            category = self._motion_generator_category(key)
                        elif plugin_name == "ring_artifact_ct":
                            category = self._ring_generator_category(key)
                        elif plugin_name.startswith("noise_denoising"):
                            category = self._denoising_generator_category(key)
                            display = self.generator_names.get(
                                plugin_name,
                                humanize(plugin_name),
                            )
                            category = f"{category} · {display}"
                        else:
                            display = self.generator_names.get(
                                plugin_name,
                                humanize(plugin_name),
                            )
                            category = f"Generator · {display}"
                        if isinstance(item, dict):
                            self._append_leaf_paths(
                                categories,
                                item,
                                path,
                                category,
                            )
                        else:
                            categories.setdefault(category, []).append(path)
                continue
            if section == "loss":
                defaults = value.get("default_by_task", {})
                self._append_leaf_paths(
                    categories,
                    defaults,
                    ("loss", "default_by_task"),
                    "Loss functions · Defaults",
                )
                for plugin_name, plugin_values in value.get(
                    "parameters", {}
                ).items():
                    display = self.loss_names.get(
                        plugin_name,
                        humanize(plugin_name),
                    )
                    self._append_leaf_paths(
                        categories,
                        plugin_values,
                        ("loss", "parameters", plugin_name),
                        f"Loss function · {display}",
                    )
                continue
            label = SECTION_LABELS.get(section, humanize(section))
            self._append_leaf_paths(
                categories,
                value,
                (section,),
                label,
            )
        return categories

    def _build(self) -> None:
        ttk = self.ttk
        outer = ttk.Frame(self.window, padding=10)
        outer.pack(fill="both", expand=True)
        top = ttk.Frame(outer, style="Header.TFrame", padding=(12, 8))
        top.pack(fill="x", pady=(0, 8))
        top.columnconfigure(0, weight=1)
        ttk.Label(
            top,
            text="Settings",
            style="CompactTitle.TLabel",
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            top,
            text=(
                "Color changes are applied immediately. Other values are "
                "applied or saved with the buttons below."
            ),
            style="CompactSub.TLabel",
        ).grid(row=1, column=0, sticky="w")
        switch = ttk.Frame(top, style="Header.TFrame")
        switch.grid(row=0, column=1, rowspan=2, sticky="e", padx=(20, 0))
        ttk.Label(
            switch, text="Simple", style="CompactSub.TLabel"
        ).pack(side="left", padx=(0, 6))
        self.mode_toggle = self.tk.Canvas(
            switch, width=54, height=26, highlightthickness=0,
            borderwidth=0, takefocus=True, cursor="hand2",
        )
        self.mode_toggle.pack(side="left")
        self.mode_toggle.bind("<Button-1>", self._toggle_parameter_mode)
        self.mode_toggle.bind("<space>", self._toggle_parameter_mode)
        self.mode_toggle.bind("<Return>", self._toggle_parameter_mode)
        ttk.Label(
            switch, text="Full", style="CompactSub.TLabel"
        ).pack(side="left", padx=(6, 0))
        ttk.Label(
            top, text=self.parameter_path, style="CompactSub.TLabel"
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(3, 0))

        body = ttk.Panedwindow(outer, orient="horizontal")
        body.pack(fill="both", expand=True)
        navigation = ttk.Frame(body, style="Card.TFrame", padding=8)
        navigation.rowconfigure(1, weight=1)
        navigation.columnconfigure(0, weight=1)
        ttk.Entry(navigation, textvariable=self.search_var).grid(
            row=0,
            column=0,
            sticky="ew",
            pady=(0, 6),
        )
        self.search_var.trace_add("write", self._refresh_categories)
        self.category_list = self.tk.Listbox(
            navigation,
            exportselection=False,
            relief="flat",
            borderwidth=0,
            activestyle="none",
        )
        self.category_list.grid(row=1, column=0, sticky="nsew")
        self.category_list.bind("<<ListboxSelect>>", self._category_selected)
        body.add(navigation, weight=1)

        editor_host = ttk.Frame(body, style="Card.TFrame", padding=4)
        editor_host.rowconfigure(0, weight=1)
        editor_host.columnconfigure(0, weight=1)
        self.scroll = ScrollableFrame(editor_host, self.working)
        self.scroll.grid(row=0, column=0, sticky="nsew")
        self.scroll.content.columnconfigure(1, weight=1)
        self.scroll.content.columnconfigure(2, weight=0)
        body.add(editor_host, weight=4)

        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=(8, 0))
        ttk.Button(
            actions,
            text="Reset current section",
            command=self.reset_category,
        ).pack(side="left")
        ttk.Button(
            actions,
            text="Reset all defaults",
            command=self.reset_all,
        ).pack(side="left", padx=(6, 0))
        ttk.Button(
            actions,
            text="Cancel",
            command=self.cancel,
        ).pack(side="right")
        ttk.Button(
            actions,
            text="Save",
            command=self.save,
            style="Accent.TButton",
        ).pack(side="right", padx=(6, 0))
        self._configure_native_colors()
        self._refresh_categories()
        if self.category_list.size() > 0:
            self.category_list.selection_set(0)
            self._category_selected()

    def _configure_native_colors(self) -> None:
        colors = self.working["colors"]
        self.window.configure(background=colors["background"])
        self.category_list.configure(
            background=colors["input"],
            foreground=colors["text"],
            selectbackground=colors["accent"],
            selectforeground="#ffffff",
            highlightthickness=1,
            highlightbackground=colors["moonlight"],
        )
        self.scroll.apply_theme(self.working)
        self._draw_mode_toggle()

    def _draw_mode_toggle(self) -> None:
        """Draw the Simple / Full sliding switch in the active palette."""
        colors = self.working["colors"]
        canvas = self.mode_toggle
        canvas.delete("all")
        canvas.configure(background=colors["panel_alt"])
        full = bool(self.full_parameters_var.get())
        canvas.create_oval(2, 2, 52, 24, fill=colors["input"],
                           outline=colors["border"])
        canvas.create_rectangle(13, 2, 41, 24, fill=colors["input"],
                                outline="")
        if full:
            canvas.create_oval(29, 3, 51, 23, fill=colors["accent"],
                               outline=colors["accent"])
        else:
            canvas.create_oval(3, 3, 25, 23, fill=colors["muted"],
                               outline=colors["muted"])

    def _toggle_parameter_mode(self, _event: Any = None) -> None:
        self.full_parameters_var.set(not self.full_parameters_var.get())
        self._draw_mode_toggle()
        self._refresh_categories()

    def _visible_paths(self, label: str) -> List[Tuple[str, ...]]:
        paths = self.category_paths.get(label, [])
        if self.full_parameters_var.get():
            return list(paths)
        return [
            path for path in paths
            if path in SIMPLE_PARAMETER_PATHS
            or path[:2] == ("loss", "default_by_task")
        ]

    def _refresh_categories(self, *_args: Any) -> None:
        query = self.search_var.get().strip().lower()
        current = self.category_var.get()
        self.category_list.delete(0, "end")
        labels = []
        for label in self.category_paths:
            paths = self._visible_paths(label)
            if not paths:
                continue
            searchable = " ".join(
                [label, *[" ".join(path) for path in paths]]
            ).lower()
            if query and query not in searchable:
                continue
            labels.append(label)
            self.category_list.insert("end", label)
        if not labels:
            self._clear_editor()
            return
        index = labels.index(current) if current in labels else 0
        self.category_list.selection_set(index)
        self.category_list.activate(index)
        self._category_selected()

    def _category_selected(self, _event: Any = None) -> None:
        selection = self.category_list.curselection()
        if not selection:
            return
        label = str(self.category_list.get(selection[0]))
        self.category_var.set(label)
        self._render_category(label)

    def _clear_editor(self) -> None:
        for child in self.scroll.content.winfo_children():
            child.destroy()
        self.bindings.clear()

    def _render_category(self, label: str) -> None:
        self._clear_editor()
        ttk = self.ttk
        paths = self._visible_paths(label)
        for row, path in enumerate(paths):
            value = get_nested(self.working, path)
            metadata = field_metadata(path, value)
            if path[:2] == ("loss", "default_by_task"):
                task = str(path[-1])
                metadata["widget"] = "choice"
                metadata["choices"] = [
                    record.name
                    for record in self.loss_records
                    if record.supports(task)
                ]
                metadata["description"] = (
                    "Default loss plug-in selected for this task when no "
                    "explicit run-time choice is supplied."
                )
            label_widget = ttk.Label(
                self.scroll.content,
                text=str(metadata["label"]),
                style="Card.TLabel",
            )
            label_widget.grid(
                row=row * 2,
                column=0,
                sticky="w",
                padx=(0, 14),
                pady=(5, 0),
            )
            description = str(metadata.get("description", ""))
            if description:
                ttk.Label(
                    self.scroll.content,
                    text=description,
                    style="InfoName.TLabel",
                ).grid(
                    row=row * 2 + 1,
                    column=0,
                    columnspan=3,
                    sticky="w",
                    pady=(0, 3),
                )
            binding = self._create_field(path, value, metadata)
            default_value = self._default_value(path)
            ttk.Label(
                self.scroll.content,
                text=f"Default: {self._format_value(default_value)}",
                style="InfoName.TLabel",
            ).grid(
                row=row * 2,
                column=2,
                sticky="w",
                padx=(12, 4),
                pady=(5, 0),
            )
            binding.variable.trace_add(
                "write",
                lambda *_args, current_path=path: self._field_changed(
                    current_path
                ),
            )
            self.bindings[path] = binding

    def _create_field(
        self,
        path: Tuple[str, ...],
        value: Any,
        metadata: Dict[str, Any],
    ) -> FieldBinding:
        ttk = self.ttk
        row = self._visible_paths(self.category_var.get()).index(path) * 2
        widget_type = str(metadata["widget"])
        if widget_type == "boolean":
            variable = self.tk.BooleanVar(value=bool(value))
            widget = ttk.Checkbutton(
                self.scroll.content,
                variable=variable,
            )
            widget.grid(row=row, column=1, sticky="w", pady=(5, 0))
            return FieldBinding(path, variable, widget_type)
        if widget_type == "choice":
            variable = self.tk.StringVar(value=str(value))
            widget = ttk.Combobox(
                self.scroll.content,
                textvariable=variable,
                values=list(metadata.get("choices", [])),
                state="readonly",
            )
            widget.grid(row=row, column=1, sticky="ew", pady=(5, 0))
            return FieldBinding(path, variable, widget_type)
        if widget_type == "color":
            variable = self.tk.StringVar(value=str(value))
            holder = ttk.Frame(self.scroll.content, style="Card.TFrame")
            holder.grid(row=row, column=1, sticky="ew", pady=(5, 0))
            holder.columnconfigure(0, weight=1)
            entry = ttk.Entry(holder, textvariable=variable)
            entry.grid(row=0, column=0, sticky="ew")
            swatch = self.tk.Button(
                holder,
                width=4,
                relief="flat",
                borderwidth=0,
                command=lambda current_path=path: self.choose_color(
                    current_path
                ),
            )
            swatch.grid(row=0, column=1, padx=(6, 0))
            self._update_swatch(swatch, str(value))
            return FieldBinding(path, variable, widget_type, swatch)
        variable = self.tk.StringVar(value=self._format_value(value))
        widget = ttk.Entry(self.scroll.content, textvariable=variable)
        widget.grid(row=row, column=1, sticky="ew", pady=(5, 0))
        return FieldBinding(path, variable, widget_type)

    def _default_value(self, path: Tuple[str, ...]) -> Any:
        try:
            return get_nested(self.defaults, path)
        except Exception:
            return "–"

    @staticmethod
    def _format_value(value: Any) -> str:
        if isinstance(value, (list, dict)) or value is None:
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    def _parse_value(
        self,
        binding: FieldBinding,
        reference: Any,
    ) -> Any:
        if binding.widget_type == "boolean":
            return bool(binding.variable.get())
        text = str(binding.variable.get()).strip()
        if binding.widget_type == "integer":
            return int(text)
        if binding.widget_type == "float":
            return float(text)
        if binding.widget_type == "json" or reference is None:
            return json.loads(text)
        return text

    def _field_changed(self, path: Tuple[str, ...]) -> None:
        binding = self.bindings.get(path)
        if binding is None:
            return
        reference = get_nested(self.working, path)
        try:
            value = self._parse_value(binding, reference)
        except (ValueError, TypeError, json.JSONDecodeError):
            return
        if binding.widget_type == "color":
            color = str(value).strip()
            if not self._valid_color(color):
                return
            value = color
            self._update_swatch(binding.swatch, color)
        if path == ("appearance", "mode"):
            select_appearance(self.working, str(value))
            self.on_live_theme(copy.deepcopy(self.working))
            self._configure_native_colors()
            self._render_category("Colors")
            return
        set_nested(self.working, path, value)
        if binding.widget_type == "color":
            remember_active_colors(self.working)
            self.on_live_theme(copy.deepcopy(self.working))
            self._configure_native_colors()

    def choose_color(self, path: Tuple[str, ...]) -> None:
        binding = self.bindings[path]
        current = str(binding.variable.get())
        _rgb, selected = self.colorchooser.askcolor(
            color=current,
            parent=self.window,
            title="Choose color",
        )
        if selected:
            binding.variable.set(str(selected).lower())

    def _valid_color(self, color: str) -> bool:
        try:
            self.window.winfo_rgb(color)
            return True
        except self.tk.TclError:
            return False

    @staticmethod
    def _update_swatch(widget: Any, color: str) -> None:
        try:
            widget.configure(background=color, activebackground=color)
        except Exception:
            pass

    def _collect_visible(self) -> None:
        for path, binding in self.bindings.items():
            reference = get_nested(self.working, path)
            value = self._parse_value(binding, reference)
            metadata = field_metadata(path, reference)
            minimum = metadata.get("minimum")
            maximum = metadata.get("maximum")
            if isinstance(value, (int, float)) and minimum is not None:
                if value < minimum:
                    raise ValueError(
                        f"{metadata['label']} must be at least {minimum}."
                    )
            if isinstance(value, (int, float)) and maximum is not None:
                if value > maximum:
                    raise ValueError(
                        f"{metadata['label']} must not exceed {maximum}."
                    )
            if binding.widget_type == "color" and not self._valid_color(
                str(value)
            ):
                raise ValueError(f"Invalid color: {value}")
            set_nested(self.working, path, value)

    def apply(self) -> None:
        try:
            self._collect_visible()
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.messagebox.showerror(
                "Invalid parameter",
                str(exc),
                parent=self.window,
            )
            return
        remember_active_colors(self.working)
        self.on_live_theme(copy.deepcopy(self.working))
        self.on_saved(copy.deepcopy(self.working))
        self.original = copy.deepcopy(self.working)

    def save(self) -> None:
        try:
            self._collect_visible()
            remember_active_colors(self.working)
            save_json_atomic(self.parameter_path, self.working)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self.messagebox.showerror(
                "Settings could not be saved",
                str(exc),
                parent=self.window,
            )
            return
        self.on_live_theme(copy.deepcopy(self.working))
        self.on_saved(copy.deepcopy(self.working))
        self.original = copy.deepcopy(self.working)
        self.window.destroy()

    def reset_category(self) -> None:
        defaults = self.defaults
        label = self.category_var.get()
        for path in self._visible_paths(label):
            try:
                value = get_nested(defaults, path)
            except Exception:
                continue
            set_nested(self.working, path, copy.deepcopy(value))
        if label == "Colors":
            select_appearance(self.working, "system")
        self._render_category(label)
        self.on_live_theme(copy.deepcopy(self.working))
        self._configure_native_colors()

    def reset_all(self) -> None:
        self.working = copy.deepcopy(self.defaults)
        self.category_paths = self._build_category_paths()
        self._refresh_categories()
        self.on_live_theme(copy.deepcopy(self.working))
        self._configure_native_colors()

    def cancel(self) -> None:
        self.on_live_theme(copy.deepcopy(self.original))
        self.window.destroy()
