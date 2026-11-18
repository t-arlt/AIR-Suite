"""Matplotlib graphs embedded in the compact Tkinter GUI."""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from air_core.gui.graph_table import bind_graph_table


def _graph_palette(configuration: Dict[str, Any], primary: str) -> List[str]:
    colors = configuration["colors"]
    candidates = [
        colors[primary],
        colors["accent"],
        colors["success"],
        colors["warning"],
        colors["progress_scanner"],
        colors["moonlight_active"],
        colors["danger"],
        colors["cpu_curve"],
        colors["vram_curve"],
        colors["ram_curve"],
    ]
    result = []
    for color in candidates:
        if color not in result:
            result.append(color)
    return result


def _integer_epoch_axis(axis: Any) -> None:
    """Use only natural-number tick labels on an epoch axis."""
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=2))


def _set_integer_xlim(axis: Any, minimum: int, maximum: int) -> None:
    """Apply a readable integer epoch range, including the one-point case."""
    minimum = max(1, int(minimum))
    maximum = max(minimum, int(maximum))
    if minimum == maximum:
        axis.set_xlim(minimum - 0.5, maximum + 0.5)
    else:
        axis.set_xlim(minimum, maximum)
    _integer_epoch_axis(axis)


class MetricGraph:
    """One host-utilization curve with a translucent fill."""

    def __init__(
        self,
        parent: Any,
        title: str,
        color_key: str,
        configuration: Dict[str, Any],
    ) -> None:
        from tkinter import ttk

        self.title = title
        self.color_key = color_key
        self.configuration = configuration
        self.values: Deque[float] = deque(
            maxlen=int(configuration["gui"]["metric_history"])
        )
        self.current: Optional[float] = None
        self.total_samples = 0
        self.sample_numbers: Deque[int] = deque(
            maxlen=int(configuration["gui"]["metric_history"])
        )
        self.frame = ttk.Frame(parent, style="Inner.TFrame", padding=2)
        self.figure = Figure(figsize=(3.0, 0.95), dpi=100)
        self.axis = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.frame)
        self.widget = self.canvas.get_tk_widget()
        self.widget.pack(fill="both", expand=True)
        self.apply_theme(configuration)
        bind_graph_table(
            self, f"{title} history", self.table_data,
            "Sample number and measured utilization (%) in chronological order.",
        )

    def grid(self, **kwargs: Any) -> None:
        self.frame.grid(**kwargs)

    def apply_theme(self, configuration: Dict[str, Any]) -> None:
        """Apply the palette and preserve the configured history limit."""
        self.configuration = configuration
        maximum = max(10, int(configuration["gui"]["metric_history"]))
        if self.values.maxlen != maximum:
            self.values = deque(self.values, maxlen=maximum)
            self.sample_numbers = deque(self.sample_numbers, maxlen=maximum)
        colors = configuration["colors"]
        background = colors["graph_background"]
        self.figure.patch.set_facecolor(background)
        self.figure.patch.set_alpha(1.0)
        self.axis.set_facecolor(background)
        self.widget.configure(
            background=background,
            highlightthickness=0,
            borderwidth=0,
        )
        self._redraw()
        self.canvas.draw_idle()

    def add_value(self, value: Optional[float]) -> None:
        self.total_samples += 1
        self.sample_numbers.append(self.total_samples)
        if value is None or not np.isfinite(value):
            self.current = None
            self.values.append(float("nan"))
        else:
            self.current = float(np.clip(value, 0.0, 100.0))
            self.values.append(self.current)
        self._redraw()

    def table_data(self) -> Tuple[List[str], List[List[Any]]]:
        """Return raw utilization samples in plotted order."""
        return (
            ["Sample", f"{self.title} (%)"],
            [[number, value] for number, value in
             zip(self.sample_numbers, self.values)],
        )

    def _style_axis(self) -> None:
        colors = self.configuration["colors"]
        self.axis.set_facecolor(colors["graph_background"])
        self.axis.set_ylim(0.0, 100.0)
        self.axis.set_yticks((0, 100))
        self.axis.set_xticks([])
        self.axis.tick_params(
            axis="y",
            colors=colors["muted"],
            labelsize=6,
            length=0,
        )
        for spine in self.axis.spines.values():
            spine.set_color(colors["border"])
        self.axis.grid(
            axis="y",
            color=colors["border"],
            linewidth=0.6,
            alpha=0.65,
        )

    def _redraw(self) -> None:
        colors = self.configuration["colors"]
        accent = colors[self.color_key]
        self.axis.clear()
        self._style_axis()
        values = np.asarray(list(self.values), dtype=np.float32)
        if values.size:
            x_values = np.arange(values.size, dtype=np.float32)
            self.axis.fill_between(
                x_values,
                values,
                0.0,
                color=accent,
                alpha=0.22,
                linewidth=0.0,
            )
            self.axis.plot(x_values, values, color=accent, linewidth=1.6)
            self.axis.set_xlim(0, max(1, values.size - 1))
        value_text = "n/a" if self.current is None else f"{self.current:5.1f}%"
        self.axis.text(
            0.02,
            0.94,
            self.title,
            transform=self.axis.transAxes,
            va="top",
            color=colors["text"],
            fontsize=7.5,
            fontweight="bold",
        )
        self.axis.text(
            0.98,
            0.94,
            value_text,
            transform=self.axis.transAxes,
            va="top",
            ha="right",
            color=accent,
            fontsize=7.5,
            fontweight="bold",
        )
        self.figure.tight_layout(pad=0.25)
        self.canvas.draw_idle()


class MultiMetricGraph:
    """One line per selected physical GPU in a shared diagram."""

    def __init__(
        self,
        parent: Any,
        title: str,
        color_key: str,
        configuration: Dict[str, Any],
    ) -> None:
        from tkinter import ttk

        self.title = title
        self.color_key = color_key
        self.configuration = configuration
        self.values: Dict[str, Deque[float]] = {}
        self.current: Dict[str, float] = {}
        self.total_samples = 0
        self.sample_numbers: Deque[int] = deque(
            maxlen=int(configuration["gui"]["metric_history"])
        )
        self.frame = ttk.Frame(parent, style="Inner.TFrame", padding=2)
        self.figure = Figure(figsize=(3.0, 0.95), dpi=100)
        self.axis = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.frame)
        self.widget = self.canvas.get_tk_widget()
        self.widget.pack(fill="both", expand=True)
        self.apply_theme(configuration)
        bind_graph_table(
            self, f"{title} by GPU", self.table_data,
            "All detected physical GPUs; sampled utilization in percent. "
            "Blank cells indicate unavailable measurements.",
        )

    def grid(self, **kwargs: Any) -> None:
        self.frame.grid(**kwargs)

    def apply_theme(self, configuration: Dict[str, Any]) -> None:
        self.configuration = configuration
        maximum = max(10, int(configuration["gui"]["metric_history"]))
        self.values = {
            key: deque(history, maxlen=maximum)
            for key, history in self.values.items()
        }
        self.sample_numbers = deque(self.sample_numbers, maxlen=maximum)
        colors = configuration["colors"]
        self.figure.set_facecolor(colors["graph_background"])
        self.figure.patch.set_alpha(1.0)
        self.axis.set_facecolor(colors["graph_background"])
        self.widget.configure(
            background=colors["graph_background"],
            highlightthickness=0,
            borderwidth=0,
        )
        self._redraw()

    def add_values(self, values: Dict[str, Any]) -> None:
        """Store synchronized history for every detected physical GPU."""
        maximum = max(10, int(self.configuration["gui"]["metric_history"]))
        self.total_samples += 1
        previous_length = len(self.sample_numbers)
        self.sample_numbers.append(self.total_samples)
        parsed: Dict[str, float] = {}
        for gpu_id, raw_value in values.items():
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                parsed[str(gpu_id)] = float(np.clip(value, 0.0, 100.0))
        for key in parsed:
            if key not in self.values:
                self.values[key] = deque(
                    [float("nan")] * previous_length, maxlen=maximum
                )
        for key, history in self.values.items():
            history.append(parsed.get(key, float("nan")))
        self.current = parsed
        self._redraw()

    def table_data(self) -> Tuple[List[str], List[List[Any]]]:
        """Return synchronized history for each physical GPU."""
        keys = sorted(
            self.values,
            key=lambda value: (0, int(value)) if value.isdigit()
            else (1, value),
        )
        columns = ["Sample"] + [f"GPU {key} (%)" for key in keys]
        series = [list(self.values[key]) for key in keys]
        rows = [
            [sample] + [values[index] for values in series]
            for index, sample in enumerate(self.sample_numbers)
        ]
        return columns, rows

    def _redraw(self) -> None:
        colors = self.configuration["colors"]
        palette = _graph_palette(self.configuration, self.color_key)
        self.axis.clear()
        self.axis.set_facecolor(colors["graph_background"])
        self.axis.set_ylim(0.0, 100.0)
        self.axis.set_yticks((0, 100))
        self.axis.set_xticks([])
        self.axis.tick_params(
            axis="y",
            colors=colors["muted"],
            labelsize=6,
            length=0,
        )
        for spine in self.axis.spines.values():
            spine.set_color(colors["border"])
        self.axis.grid(
            axis="y",
            color=colors["border"],
            linewidth=0.6,
            alpha=0.65,
        )
        maximum_length = 0
        for index, gpu_id in enumerate(sorted(self.values, key=str)):
            history = np.asarray(self.values[gpu_id], dtype=np.float32)
            if not history.size:
                continue
            x_values = np.arange(history.size, dtype=np.float32)
            color = palette[index % len(palette)]
            current = self.current.get(gpu_id)
            label = f"GPU {gpu_id}"
            if current is not None:
                label += f" {current:.0f}%"
            self.axis.plot(
                x_values,
                history,
                color=color,
                linewidth=1.5,
                label=label,
            )
            self.axis.fill_between(
                x_values,
                history,
                0.0,
                color=color,
                alpha=0.08,
                linewidth=0.0,
            )
            maximum_length = max(maximum_length, history.size)
        if maximum_length:
            self.axis.set_xlim(0, max(1, maximum_length - 1))
            legend = self.axis.legend(
                loc="lower left",
                fontsize=5.5,
                frameon=False,
                ncol=max(1, min(4, len(self.values))),
            )
            for text in legend.get_texts():
                text.set_color(colors["muted"])
        self.axis.text(
            0.02,
            0.94,
            self.title,
            transform=self.axis.transAxes,
            va="top",
            color=colors["text"],
            fontsize=7.5,
            fontweight="bold",
        )
        self.figure.tight_layout(pad=0.25)
        self.canvas.draw_idle()


class LossGraph:
    """Validation-loss histories of all selected networks."""

    def __init__(self, parent: Any, configuration: Dict[str, Any]) -> None:
        from tkinter import ttk

        self.configuration = configuration
        self.histories: Dict[str, Dict[str, List[float]]] = {}
        self.epoch_range: Tuple[int, int] = (1, 1)
        self.frame = ttk.Frame(parent, style="Inner.TFrame", padding=2)
        self.figure = Figure(figsize=(5.0, 3.0), dpi=100)
        self.axis = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.frame)
        self.widget = self.canvas.get_tk_widget()
        self.widget.pack(fill="both", expand=True)
        self.apply_theme(configuration)
        bind_graph_table(
            self, "Training and validation loss", self.table_data,
            "Raw loss values per epoch and CNN/loss candidate. "
            "Different loss definitions are not directly comparable.",
        )

    def grid(self, **kwargs: Any) -> None:
        self.frame.grid(**kwargs)

    def bind_open(self, callback: Any) -> None:
        """Keep a right-click shortcut to the complete training overview CSV."""
        # Preserve the overview-CSV shortcut without replacing the graph table.
        self.widget.bind("<Button-3>", callback, add="+")
        self.widget.configure(cursor="hand2")

    def apply_theme(self, configuration: Dict[str, Any]) -> None:
        self.configuration = configuration
        colors = configuration["colors"]
        self.figure.set_facecolor(colors["graph_background"])
        self.figure.patch.set_alpha(1.0)
        self.axis.set_facecolor(colors["graph_background"])
        self.widget.configure(
            background=colors["graph_background"],
            highlightthickness=0,
            borderwidth=0,
        )
        self._redraw()

    def update_network(self, payload: Dict[str, Any]) -> None:
        name = str(
            payload.get("candidate_display_name")
            or payload.get("candidate_id")
            or payload.get("display_name")
            or payload.get("network", "")
        )
        history = payload.get("history", {})
        if not name or not isinstance(history, dict):
            return
        self.histories[name] = {
            "train": list(history.get("train", [])),
            "validation": list(history.get("validation", [])),
        }
        self._redraw()

    def table_data(self) -> Tuple[List[str], List[List[Any]]]:
        candidates = sorted(self.histories.items())
        columns = ["Epoch"]
        for name, _history in candidates:
            columns.extend([f"{name} - Train", f"{name} - Validation"])
        length = max(
            (len(series) for _name, history in candidates
             for series in (history.get("train", []),
                            history.get("validation", []))),
            default=0,
        )
        rows: List[List[Any]] = []
        for index in range(length):
            row: List[Any] = [index + 1]
            for _name, history in candidates:
                for key in ("train", "validation"):
                    values = history.get(key, [])
                    row.append(values[index] if index < len(values) else None)
            rows.append(row)
        return columns, rows

    def _redraw(self) -> None:
        colors = self.configuration["colors"]
        palette = _graph_palette(self.configuration, "gpu_curve")
        self.axis.clear()
        self.axis.set_facecolor(colors["graph_background"])
        plotted = False
        minimum_epoch: Optional[int] = None
        maximum_epoch = 1
        for index, (name, history) in enumerate(sorted(self.histories.items())):
            values = np.asarray(history.get("validation", []), dtype=np.float64)
            finite = np.isfinite(values)
            if not np.any(finite):
                continue
            epochs = np.arange(1, values.size + 1, dtype=np.int64)[finite]
            self.axis.plot(
                epochs,
                values[finite],
                label=name,
                color=palette[index % len(palette)],
                linewidth=1.8,
            )
            minimum_epoch = (
                int(epochs[0])
                if minimum_epoch is None
                else min(minimum_epoch, int(epochs[0]))
            )
            maximum_epoch = max(maximum_epoch, int(epochs[-1]))
            plotted = True
        self.axis.set_title(
            "Validation-Loss",
            color=colors["text"],
            fontsize=9,
            fontweight="bold",
        )
        self.axis.set_xlabel("Epoch", color=colors["muted"], fontsize=7)
        self.axis.set_ylabel("Loss", color=colors["muted"], fontsize=7)
        self.axis.tick_params(colors=colors["muted"], labelsize=7, length=3)
        self.axis.grid(
            True,
            color=colors["border"],
            linewidth=0.6,
            alpha=0.65,
        )
        for spine in self.axis.spines.values():
            spine.set_color(colors["border"])
        if bool(self.configuration["gui"]["loss_log_scale"]) and plotted:
            self.axis.set_yscale("log")
        if plotted:
            self.epoch_range = (minimum_epoch or 1, maximum_epoch)
            _set_integer_xlim(self.axis, *self.epoch_range)
            legend = self.axis.legend(loc="best", fontsize=7, frameon=True)
            legend.get_frame().set_facecolor(colors["panel_alt"])
            legend.get_frame().set_edgecolor(colors["border"])
            for text in legend.get_texts():
                text.set_color(colors["text"])
        else:
            self.epoch_range = (1, 1)
            _integer_epoch_axis(self.axis)
            self.axis.text(
                0.5,
                0.5,
                "Loss appears after the first validation.",
                transform=self.axis.transAxes,
                ha="center",
                va="center",
                color=colors["muted"],
                fontsize=8,
            )
        self.figure.subplots_adjust(
            left=0.13,
            right=0.97,
            bottom=0.20,
            top=0.88,
        )
        self.canvas.draw_idle()


class HyperparameterGraph:
    """Normalized history of closed-loop controls on the epoch axis."""

    def __init__(self, parent: Any, configuration: Dict[str, Any]) -> None:
        from tkinter import ttk

        self.configuration = configuration
        self.history: List[Dict[str, Any]] = []
        self.epoch_range: Tuple[int, int] = (1, 1)
        self.frame = ttk.Frame(parent, style="Inner.TFrame", padding=2)
        self.figure = Figure(figsize=(5.0, 2.6), dpi=100)
        self.axis = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.frame)
        self.widget = self.canvas.get_tk_widget()
        self.widget.pack(fill="both", expand=True)
        self.apply_theme(configuration)
        bind_graph_table(
            self, "Autonomous training history", self.table_data,
            "Raw values; each plotted series is independently normalized.",
        )

    def grid(self, **kwargs: Any) -> None:
        self.frame.grid(**kwargs)

    def apply_theme(self, configuration: Dict[str, Any]) -> None:
        self.configuration = configuration
        colors = configuration["colors"]
        self.figure.set_facecolor(colors["graph_background"])
        self.figure.patch.set_alpha(1.0)
        self.axis.set_facecolor(colors["graph_background"])
        self.widget.configure(
            background=colors["graph_background"],
            highlightthickness=0,
            borderwidth=0,
        )
        self._redraw()

    def update_history(self, history: List[Dict[str, Any]]) -> None:
        self.history = [item for item in history if isinstance(item, dict)]
        self._redraw()

    def set_epoch_range(self, epoch_range: Tuple[int, int]) -> None:
        """Synchronize the x-axis with the validation-loss graph."""
        self.epoch_range = (
            max(1, int(epoch_range[0])),
            max(1, int(epoch_range[1])),
        )
        self._redraw()

    @staticmethod
    def _median_network_value(entry: Dict[str, Any], key: str) -> float:
        values = []
        networks = entry.get("networks", {})
        if isinstance(networks, dict):
            for network in networks.values():
                if not isinstance(network, dict):
                    continue
                hparams = network.get("hyperparameters", {})
                source = hparams if key in hparams else network
                try:
                    value = float(source.get(key, np.nan))
                except (TypeError, ValueError):
                    continue
                if np.isfinite(value):
                    values.append(value)
        return float(np.median(values)) if values else float("nan")

    @staticmethod
    def _normalize(values: np.ndarray) -> np.ndarray:
        finite = np.isfinite(values)
        result = np.full_like(values, np.nan, dtype=np.float64)
        if not np.any(finite):
            return result
        minimum = float(np.min(values[finite]))
        maximum = float(np.max(values[finite]))
        if maximum <= minimum:
            result[finite] = 0.5
        else:
            result[finite] = (values[finite] - minimum) / (maximum - minimum)
        return result

    def _entry_epochs(self) -> np.ndarray:
        epochs = []
        running = 0
        for index, item in enumerate(self.history):
            try:
                epoch = int(item.get("epoch", 0))
            except (TypeError, ValueError):
                epoch = 0
            if epoch <= 0:
                try:
                    running += max(1, int(item.get("epochs", 1)))
                except (TypeError, ValueError):
                    running += 1
                epoch = running
            else:
                running = max(running, epoch)
            epochs.append(epoch if epoch > 0 else index + 1)
        return np.asarray(epochs, dtype=np.int64)

    def table_data(self) -> Tuple[List[str], List[List[Any]]]:
        columns = [
            "Epoch", "Learning rate", "Weight decay", "Patch",
            "Base channels", "Difficulty", "New series", "Epochs/round",
            "Mask-loss scale", "Image-loss scale", "Detail-loss scale",
            "Augmentation",
        ]
        epochs = self._entry_epochs()
        rows = []
        for epoch, entry in zip(epochs, self.history):
            row = [
                int(epoch),
                self._median_network_value(entry, "learning_rate"),
                self._median_network_value(entry, "weight_decay"),
            ]
            for name in ("patch_size", "base_channels", "difficulty",
                         "new_series", "epochs"):
                try:
                    row.append(float(entry.get(name, float("nan"))))
                except (TypeError, ValueError):
                    row.append(float("nan"))
            row.extend([
                self._median_network_value(entry, "mask_loss_scale"),
                self._median_network_value(entry, "image_loss_scale"),
                self._median_network_value(entry, "detail_loss_scale"),
                self._median_network_value(entry, "augmentation_strength"),
            ])
            rows.append(row)
        return columns, rows

    def _redraw(self) -> None:
        colors = self.configuration["colors"]
        self.axis.clear()
        self.axis.set_facecolor(colors["graph_background"])
        palette = _graph_palette(self.configuration, "hyperparameter_curve")
        plotted = False
        if self.history:
            epochs = self._entry_epochs()
            series = {
                "Learning Rate": np.asarray(
                    [self._median_network_value(item, "learning_rate")
                     for item in self.history],
                    dtype=np.float64,
                ),
                "Weight Decay": np.asarray(
                    [self._median_network_value(item, "weight_decay")
                     for item in self.history],
                    dtype=np.float64,
                ),
                "Patch": np.asarray(
                    [float(item.get("patch_size", np.nan))
                     for item in self.history],
                    dtype=np.float64,
                ),
                "Base channels": np.asarray(
                    [float(item.get("base_channels", np.nan))
                     for item in self.history],
                    dtype=np.float64,
                ),
                "Difficulty": np.asarray(
                    [float(item.get("difficulty", np.nan))
                     for item in self.history],
                    dtype=np.float64,
                ),
                "New series": np.asarray(
                    [float(item.get("new_series", np.nan))
                     for item in self.history],
                    dtype=np.float64,
                ),
                "Epochs/round": np.asarray(
                    [float(item.get("epochs", np.nan))
                     for item in self.history],
                    dtype=np.float64,
                ),
                "Mask-loss scale": np.asarray(
                    [self._median_network_value(item, "mask_loss_scale")
                     for item in self.history],
                    dtype=np.float64,
                ),
                "Image-loss scale": np.asarray(
                    [self._median_network_value(item, "image_loss_scale")
                     for item in self.history],
                    dtype=np.float64,
                ),
                "Detail-loss scale": np.asarray(
                    [self._median_network_value(item, "detail_loss_scale")
                     for item in self.history],
                    dtype=np.float64,
                ),
                "Augmentation": np.asarray(
                    [self._median_network_value(
                        item,
                        "augmentation_strength",
                    ) for item in self.history],
                    dtype=np.float64,
                ),
            }
            for index, (label, values) in enumerate(series.items()):
                normalized = self._normalize(values)
                finite = np.isfinite(normalized)
                if not np.any(finite):
                    continue
                self.axis.plot(
                    epochs[finite],
                    normalized[finite],
                    label=label,
                    color=palette[index % len(palette)],
                    linewidth=1.35,
                )
                plotted = True
            if plotted:
                legend = self.axis.legend(
                    loc="best",
                    fontsize=5.4,
                    frameon=True,
                    ncol=3,
                )
                legend.get_frame().set_facecolor(colors["panel_alt"])
                legend.get_frame().set_edgecolor(colors["border"])
                for text in legend.get_texts():
                    text.set_color(colors["text"])
        if not plotted:
            self.axis.text(
                0.5,
                0.5,
                "Adaptive parameters appear after round 1.",
                transform=self.axis.transAxes,
                ha="center",
                va="center",
                color=colors["muted"],
                fontsize=8,
            )
        self.axis.set_ylim(-0.05, 1.05)
        self.axis.set_title(
            "Autonomous strategy parameters (normalized)",
            color=colors["text"],
            fontsize=8.5,
            fontweight="bold",
        )
        self.axis.set_xlabel("Epoch", color=colors["muted"], fontsize=7)
        self.axis.set_yticks((0.0, 0.5, 1.0))
        self.axis.tick_params(colors=colors["muted"], labelsize=6, length=2)
        self.axis.grid(
            True,
            color=colors["border"],
            linewidth=0.6,
            alpha=0.65,
        )
        for spine in self.axis.spines.values():
            spine.set_color(colors["border"])
        _set_integer_xlim(self.axis, *self.epoch_range)
        self.figure.tight_layout(pad=0.6)
        self.canvas.draw_idle()


class CandidateParameterGraph:
    """Normalized per-epoch candidate parameters for one thematic tab."""

    def __init__(
        self,
        parent: Any,
        configuration: Dict[str, Any],
        title: str,
        mode: str,
    ) -> None:
        from tkinter import ttk

        self.configuration = configuration
        self.title = title
        self.mode = mode
        self.records: Dict[str, Dict[int, Dict[str, Any]]] = {}
        self.epoch_range: Tuple[int, int] = (1, 1)
        self.frame = ttk.Frame(parent, style="Inner.TFrame", padding=2)
        self.figure = Figure(figsize=(5.0, 2.6), dpi=100)
        self.axis = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.frame)
        self.widget = self.canvas.get_tk_widget()
        self.widget.pack(fill="both", expand=True)
        self.apply_theme(configuration)
        bind_graph_table(
            self, title, self.table_data,
            "Raw per-epoch median across candidates. Each plotted series "
            "is independently normalized for display.",
        )

    def grid(self, **kwargs: Any) -> None:
        self.frame.grid(**kwargs)

    def apply_theme(self, configuration: Dict[str, Any]) -> None:
        self.configuration = configuration
        colors = configuration["colors"]
        self.figure.set_facecolor(colors["graph_background"])
        self.figure.patch.set_alpha(1.0)
        self.axis.set_facecolor(colors["graph_background"])
        self.widget.configure(
            background=colors["graph_background"],
            highlightthickness=0,
            borderwidth=0,
        )
        self._redraw()

    def set_epoch_range(self, epoch_range: Tuple[int, int]) -> None:
        self.epoch_range = (
            max(1, int(epoch_range[0])),
            max(1, int(epoch_range[1])),
        )
        self._redraw()

    def update_candidate(self, payload: Dict[str, Any]) -> None:
        candidate = str(
            payload.get("candidate_id")
            or payload.get("network", "candidate")
        )
        try:
            epoch = max(1, int(payload.get("epoch", 1)))
        except (TypeError, ValueError):
            epoch = 1
        self.records.setdefault(candidate, {})[epoch] = dict(payload)
        self._redraw()

    @staticmethod
    def _normalize(values: np.ndarray) -> np.ndarray:
        finite = np.isfinite(values)
        result = np.full_like(values, np.nan, dtype=np.float64)
        if not np.any(finite):
            return result
        minimum = float(np.min(values[finite]))
        maximum = float(np.max(values[finite]))
        if maximum <= minimum:
            result[finite] = 0.5
        else:
            result[finite] = (values[finite] - minimum) / (
                maximum - minimum
            )
        return result

    @staticmethod
    def _nested_value(record: Dict[str, Any], path: Tuple[str, ...]) -> float:
        value: Any = record
        for key in path:
            if not isinstance(value, dict):
                return float("nan")
            value = value.get(key)
        try:
            number = float(value)
        except (TypeError, ValueError):
            return float("nan")
        return number if np.isfinite(number) else float("nan")

    def _definitions(self) -> List[Tuple[str, Tuple[str, ...]]]:
        if self.mode == "hardware":
            return [
                ("Batch/GPU", ("batch_per_gpu",)),
                ("GPU util.", ("performance", "gpu_utilization_mean")),
                (
                    "VRAM peak",
                    ("performance", "effective_vram_peak_percent"),
                ),
                ("CPU util.", ("performance", "cpu_utilization_mean")),
                ("RAM util.", ("performance", "ram_utilization_mean")),
                (
                    "Data wait",
                    ("performance", "data_loading_time"),
                ),
                (
                    "Loader queue",
                    ("performance", "data_loader_queue_depth_mean"),
                ),
                (
                    "Producer queue",
                    ("performance", "producer_queue_depth_mean"),
                ),
            ]
        return [
            ("Learning rate", ("hyperparameters", "learning_rate")),
            ("Weight decay", ("hyperparameters", "weight_decay")),
            ("Mask loss", ("hyperparameters", "mask_loss_scale")),
            ("Image loss", ("hyperparameters", "image_loss_scale")),
            ("Detail loss", ("hyperparameters", "detail_loss_scale")),
            (
                "Augmentation",
                ("hyperparameters", "augmentation_strength"),
            ),
            ("Samples/s", ("performance", "samples_per_second")),
            ("Optimizer steps", ("optimizer_steps_total",)),
        ]

    def _median_series(
        self,
        epochs: np.ndarray,
        path: Tuple[str, ...],
    ) -> np.ndarray:
        values = []
        for epoch in epochs:
            candidates = []
            for records in self.records.values():
                record = records.get(int(epoch))
                if record is None:
                    continue
                value = self._nested_value(record, path)
                if np.isfinite(value):
                    candidates.append(value)
            values.append(
                float(np.median(candidates))
                if candidates
                else float("nan")
            )
        return np.asarray(values, dtype=np.float64)

    def table_data(self) -> Tuple[List[str], List[List[Any]]]:
        definitions = self._definitions()
        epochs = np.asarray(sorted({
            epoch for candidate in self.records.values()
            for epoch in candidate
        }), dtype=np.int64)
        columns = ["Epoch"] + [name for name, _path in definitions]
        values = [self._median_series(epochs, path)
                  for _name, path in definitions]
        rows = [
            [int(epoch)] + [series[index] for series in values]
            for index, epoch in enumerate(epochs)
        ]
        return columns, rows

    def _redraw(self) -> None:
        colors = self.configuration["colors"]
        palette = _graph_palette(self.configuration, "hyperparameter_curve")
        self.axis.clear()
        self.axis.set_facecolor(colors["graph_background"])
        all_epochs = sorted(
            {
                epoch
                for records in self.records.values()
                for epoch in records
            }
        )
        plotted = False
        if all_epochs:
            epochs = np.asarray(all_epochs, dtype=np.int64)
            for index, (label, path) in enumerate(self._definitions()):
                values = self._median_series(epochs, path)
                normalized = self._normalize(values)
                finite = np.isfinite(normalized)
                if not np.any(finite):
                    continue
                self.axis.plot(
                    epochs[finite],
                    normalized[finite],
                    label=label,
                    color=palette[index % len(palette)],
                    linewidth=1.35,
                )
                plotted = True
        if plotted:
            legend = self.axis.legend(
                loc="best",
                fontsize=5.4,
                frameon=True,
                ncol=2,
            )
            legend.get_frame().set_facecolor(colors["panel_alt"])
            legend.get_frame().set_edgecolor(colors["border"])
            for text in legend.get_texts():
                text.set_color(colors["text"])
        else:
            self.axis.text(
                0.5,
                0.5,
                "Parameters appear after the first completed epoch.",
                transform=self.axis.transAxes,
                ha="center",
                va="center",
                color=colors["muted"],
                fontsize=8,
            )
        self.axis.set_ylim(-0.05, 1.05)
        self.axis.set_title(
            self.title,
            color=colors["text"],
            fontsize=8.5,
            fontweight="bold",
        )
        self.axis.set_xlabel("Epoch", color=colors["muted"], fontsize=7)
        self.axis.set_yticks((0.0, 0.5, 1.0))
        self.axis.tick_params(colors=colors["muted"], labelsize=6, length=2)
        self.axis.grid(
            True,
            color=colors["border"],
            linewidth=0.6,
            alpha=0.65,
        )
        for spine in self.axis.spines.values():
            spine.set_color(colors["border"])
        _set_integer_xlim(self.axis, *self.epoch_range)
        self.figure.tight_layout(pad=0.6)
        self.canvas.draw_idle()


class NetworkTrainingParameterGraph(CandidateParameterGraph):
    """Scientific training parameters and processing throughput."""

    def __init__(self, parent: Any, configuration: Dict[str, Any]) -> None:
        super().__init__(
            parent,
            configuration,
            "Network training parameters (normalized)",
            "network",
        )


class HardwareParameterGraph(CandidateParameterGraph):
    """Runtime hardware, batch and queue telemetry."""

    def __init__(self, parent: Any, configuration: Dict[str, Any]) -> None:
        super().__init__(
            parent,
            configuration,
            "Hardware parameters (normalized)",
            "hardware",
        )


class AutonomousParameterGraph(HyperparameterGraph):
    """Alias clarifying that this graph shows autonomous strategy controls."""

    pass
