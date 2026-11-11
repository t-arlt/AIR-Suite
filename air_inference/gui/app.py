"""Tkinter GUI for AIR Inference Studio & Batch Processor."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from air_inference.api import InferenceEngine
<<<<<<< HEAD
from air_inference.config.manager import load_configuration
=======
from air_inference.config.manager import (
    load_configuration, save_json_atomic,
)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
from air_inference.config.paths import (
    default_parameter_file,
    documentation_root,
)
from air_inference.files import default_output_root, discover_tiffs
from air_inference.gui.settings import InferenceSettingsDialog
from air_inference.gui.widgets import InferenceHeaderIcon, ZoomableImageCanvas
from air_inference.model_registry import (
    ModelRecord,
    rank_models,
    scan_models,
)
from air_core.selection import (
    get_selection_profile,
    list_selection_profiles,
)
from air_inference.version import APP_NAME, APP_SUBTITLE, APP_VERSION
from air_core.system_metrics import (
    available_gpu_descriptions,
    collect_system_metrics,
)
from air_core.gui.graphs import MetricGraph, MultiMetricGraph
from air_core.gui.style import apply_ttk_theme
from air_core.gui.widgets import KnightRiderProgressBar


def _open_path(path: str) -> None:
    """Open a file or folder with the operating-system default application."""
    absolute = os.path.abspath(path)
    if os.name == "nt":
        os.startfile(absolute)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", absolute])
    else:
        subprocess.Popen(["xdg-open", absolute])


def _task_label(task: str) -> str:
    return {
        "denoising": "Denoising",
        "motion_artifact": "Motion-artifact correction",
        "ring_artifact": "Ring-artifact correction",
    }.get(task, task.replace("_", " ").title())


def _format_float(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
        return f"{number:.{digits}f}" if np.isfinite(number) else "n/a"
    except (TypeError, ValueError):
        return "n/a"


class InferenceApp:
    """Thread-safe inference GUI that never imports torch or opens CUDA."""

    def __init__(self, root: Any, parameter_file: str) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, scrolledtext, ttk

        self.tk = tk
        self.ttk = ttk
        self.filedialog = filedialog
        self.messagebox = messagebox
        self.scrolledtext = scrolledtext
        self.root = root
        self.parameter_file = parameter_file
        self.configuration = load_configuration(parameter_file)
        self.messages: queue.Queue = queue.Queue()
        self.closing = False
        self.models: List[ModelRecord] = []
        self.model_items: Dict[str, ModelRecord] = {}
        self.selected_model: Optional[ModelRecord] = None
        self.image_files: List[str] = []
        self.image_items: Dict[str, str] = {}
        self.selected_image: Optional[str] = None
        self.preview_worker: Optional[threading.Thread] = None
        self.pending_preview: Optional[str] = None
        self.batch_worker: Optional[threading.Thread] = None
        self.monitor_worker: Optional[threading.Thread] = None
        self.monitor_stop = threading.Event()
        self.active_engine: Optional[InferenceEngine] = None
        self.active_preview_engine: Optional[InferenceEngine] = None
        self.output_is_automatic = True
        self.preview_path = ""
        self.started_monotonic: Optional[float] = None
        self.available_gpus = available_gpu_descriptions()
        self.gpu_vars = {
            index: tk.BooleanVar(value=True)
            for index, _name in self.available_gpus
        }
<<<<<<< HEAD
=======
        self.auto_batch_var = tk.BooleanVar(
            value=bool(self.configuration["hardware"]["auto_batch"]
                       .get("enabled", True))
        )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        self.gpu_lock = threading.Lock()
        self.selected_gpu_ids = sorted(self.gpu_vars)

        paths = self.configuration["paths"]
        self.input_var = tk.StringVar(value=str(paths.get("input_folder", "")))
        self.output_var = tk.StringVar(value=str(paths.get("output_folder", "")))
        self.model_root_var = tk.StringVar(value=str(paths.get("model_root", "")))
        self.task_filter_var = tk.StringVar(value="all")
        self.selection_profile_var = tk.StringVar(
            value=str(
                self.configuration.get("model_selection", {}).get(
                    "selection_profile",
                    "general",
                )
            )
        )
        self.input_count_var = tk.StringVar(value="0 images")
        self.model_count_var = tk.StringVar(value="0 models")
        self.status_var = tk.StringVar(value="Ready")
        self.start_var = tk.StringVar(value="–")
        self.eta_var = tk.StringVar(value="–")
        self.progress_var = tk.StringVar(value="0 / 0")
        self.current_file_var = tk.StringVar(value="–")
        self.model_var = tk.StringVar(value="No model selected")
        self.batch_var = tk.StringVar(value="–")
        initial_device = (
            "CPU"
            if not self.selected_gpu_ids
            else "CUDA: " + ",".join(map(str, self.selected_gpu_ids))
        )
        self.device_var = tk.StringVar(value=initial_device)
        self.preview_name_var = tk.StringVar(value="No preview")
        self.preview_index_var = tk.StringVar(value="0 / 0")

        gui = self.configuration["gui"]
        self.root.title(f"{APP_NAME} v{APP_VERSION}")
        self.root.geometry(f"{gui['window_width']}x{gui['window_height']}")
        self.root.minsize(gui["minimum_width"], gui["minimum_height"])
        apply_ttk_theme(self.root, self.configuration)
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self._poll_messages)
        self._start_monitor()
        if self.model_root_var.get().strip():
            self._scan_models_async()
        if self.input_var.get().strip():
            self._scan_images_async()

    def _build(self) -> None:
        container = self.ttk.Frame(self.root, padding=10)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(4, weight=1)

        self._build_header(container)
        self._build_paths(container)
        self._build_status(container)

        self.progress = KnightRiderProgressBar(container, self.configuration)
        self.progress.grid(row=3, column=0, sticky="ew", pady=(0, 7))

        workspace = self.ttk.Panedwindow(container, orient="horizontal")
        workspace.grid(row=4, column=0, sticky="nsew", pady=(0, 7))
        self._build_browsers(workspace)
        self._build_preview(workspace)
        self._build_information(workspace)

        self._build_bottom(container)

    def _build_header(self, parent: Any) -> None:
        gui = self.configuration["gui"]
        header = self.ttk.Frame(
            parent,
            style="Header.TFrame",
            padding=(12, 6),
            height=int(gui["header_height"]),
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 7))
        header.grid_propagate(False)
        header.columnconfigure(1, weight=1)
        self.header_icon = InferenceHeaderIcon(header, self.configuration)
        self.header_icon.grid(row=0, column=0, rowspan=2, padx=(0, 10))
        self.ttk.Label(
            header,
            text=f"{APP_NAME} v{APP_VERSION}",
            style="CompactTitle.TLabel",
        ).grid(row=0, column=1, sticky="sw")
        self.ttk.Label(
            header,
            text=APP_SUBTITLE,
            style="CompactSub.TLabel",
        ).grid(row=1, column=1, sticky="nw")
        self.ttk.Label(
            header,
            textvariable=self.status_var,
            style="Status.TLabel",
        ).grid(row=0, column=2, rowspan=2, sticky="e", padx=(12, 8))
        self.ttk.Button(
            header,
            text="Help",
            command=self.open_help,
        ).grid(row=0, column=3, rowspan=2, padx=(4, 0))
        self.ttk.Button(
            header,
            text="Settings",
            command=self.open_settings,
        ).grid(row=0, column=4, rowspan=2, padx=(6, 0))

    def _build_paths(self, parent: Any) -> None:
        card = self.ttk.Frame(parent, style="Card.TFrame", padding=9)
        card.grid(row=1, column=0, sticky="ew", pady=(0, 7))
        card.columnconfigure(1, weight=1)
        self._path_row(
            card,
            0,
            "Input TIFF folder",
            self.input_var,
            self.choose_input,
            self.input_count_var,
        )
        self._path_row(
            card,
            1,
            "Output folder",
            self.output_var,
            self.choose_output,
        )
        self._path_row(
            card,
            2,
            "AIR Trainer model root",
            self.model_root_var,
            self.choose_model_root,
            self.model_count_var,
        )
        self.ttk.Label(
            card,
            text="Task filter",
            style="Card.TLabel",
        ).grid(row=0, column=4, sticky="w", padx=(16, 6))
        task_filter = self.ttk.Combobox(
            card,
            textvariable=self.task_filter_var,
            state="readonly",
            values=(
                "all",
                "denoising",
                "motion_artifact",
                "ring_artifact",
            ),
            width=22,
        )
        task_filter.grid(row=0, column=5, sticky="ew")
        task_filter.bind("<<ComboboxSelected>>", self._refresh_model_tree)

        self.ttk.Label(
            card,
            text="Selection profile",
            style="Card.TLabel",
        ).grid(row=1, column=4, sticky="w", padx=(16, 6))
        profile_names = tuple(
            profile.name for profile in list_selection_profiles()
        )
        profile_box = self.ttk.Combobox(
            card,
            textvariable=self.selection_profile_var,
            state="readonly",
            values=profile_names,
            width=22,
        )
        profile_box.grid(row=1, column=5, sticky="ew")
        profile_box.bind(
            "<<ComboboxSelected>>",
            self._selection_profile_changed,
        )

        gpu_box = self.ttk.LabelFrame(
            card,
            text="Physical GPUs",
            padding=(7, 4),
        )
        gpu_box.grid(
            row=2,
            column=4,
            columnspan=2,
            sticky="nsew",
            padx=(16, 0),
        )
        if self.available_gpus:
            for column, (gpu_id, name) in enumerate(self.available_gpus):
                short_name = name if len(name) <= 20 else name[:17] + "..."
                self.ttk.Checkbutton(
                    gpu_box,
                    text=f"GPU {gpu_id}: {short_name}",
                    variable=self.gpu_vars[gpu_id],
                    command=self._gpu_changed,
                ).grid(
                    row=column // 2,
                    column=column % 2,
                    sticky="w",
                    padx=4,
                )
        else:
            self.ttk.Label(
                gpu_box,
                text="No NVIDIA GPU detected; CPU will be used.",
                style="Card.TLabel",
            ).grid(row=0, column=0, sticky="w")

        actions = self.ttk.Frame(card, style="Inner.TFrame")
        actions.grid(row=0, column=6, rowspan=3, padx=(14, 0), sticky="ns")
        self.start_button = self.ttk.Button(
            actions,
            text="Start batch processing",
            command=self.start_batch,
            style="Accent.TButton",
        )
        self.start_button.pack(fill="x")
        self.stop_button = self.ttk.Button(
            actions,
            text="Controlled stop",
            command=self.stop_batch,
            state="disabled",
            style="Danger.TButton",
        )
        self.stop_button.pack(fill="x", pady=(6, 0))
<<<<<<< HEAD
=======
        self.ttk.Checkbutton(
            actions,
            text="Automatic batch sizing",
            variable=self.auto_batch_var,
            command=self._auto_batch_changed,
        ).pack(anchor="w", pady=(6, 0))
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        self.ttk.Button(
            actions,
            text="Open output",
            command=self.open_output,
        ).pack(fill="x", pady=(6, 0))

    def _path_row(
        self,
        parent: Any,
        row: int,
        title: str,
        variable: Any,
        command: Any,
        count_variable: Optional[Any] = None,
    ) -> None:
        self.ttk.Label(parent, text=title, style="Card.TLabel").grid(
            row=row,
            column=0,
            sticky="w",
            padx=(0, 8),
            pady=3,
        )
        entry = self.ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", pady=3)
        if variable is self.output_var:
            entry.bind(
                "<KeyRelease>",
                lambda _event: self._mark_custom_output(),
            )
        self.ttk.Button(parent, text="Browse", command=command).grid(
            row=row,
            column=2,
            padx=(6, 0),
            pady=3,
        )
        if count_variable is not None:
            self.ttk.Label(
                parent,
                textvariable=count_variable,
                style="InfoName.TLabel",
            ).grid(
                row=row,
                column=3,
                sticky="w",
                padx=(7, 0),
                pady=3,
            )

    def _build_status(self, parent: Any) -> None:
        card = self.ttk.Frame(parent, style="Card.TFrame", padding=(8, 5))
        card.grid(row=2, column=0, sticky="ew", pady=(0, 7))
        values = (
            ("Start", self.start_var),
            ("Estimated end", self.eta_var),
            ("Progress", self.progress_var),
            ("Current file", self.current_file_var),
            ("Selected model", self.model_var),
            ("Batch / GPU", self.batch_var),
            ("Device", self.device_var),
        )
        for column, (title, variable) in enumerate(values):
            card.columnconfigure(column, weight=1, uniform="status")
            cell = self.ttk.Frame(card, style="Inner.TFrame", padding=(6, 1))
            cell.grid(row=0, column=column, sticky="ew")
            self.ttk.Label(
                cell,
                text=title,
                style="InfoName.TLabel",
            ).pack(anchor="w")
            self.ttk.Label(
                cell,
                textvariable=variable,
                style="InfoValue.TLabel",
            ).pack(anchor="w")

    def _build_browsers(self, parent: Any) -> None:
        frame = self.ttk.LabelFrame(parent, text="Model and image browser", padding=6)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        notebook = self.ttk.Notebook(frame)
        notebook.grid(row=0, column=0, sticky="nsew")

        model_tab = self.ttk.Frame(notebook, style="Inner.TFrame")
        model_tab.rowconfigure(0, weight=1)
        model_tab.columnconfigure(0, weight=1)
        notebook.add(model_tab, text="Models")
        columns = (
            "rank",
            "score",
            "val",
            "psnr",
            "ssim",
            "edge",
            "dice",
            "epoch",
        )
        self.model_tree = self.ttk.Treeview(
            model_tab,
            columns=columns,
            show="tree headings",
            height=16,
        )
        self.model_tree.heading("#0", text="Task / model")
        headings = {
            "rank": "#",
            "score": "Score",
            "val": "Validation",
            "psnr": "PSNR",
            "ssim": "SSIM",
            "edge": "Edge",
            "dice": "Dice",
            "epoch": "Epoch",
        }
        widths = {
            "rank": 34,
            "score": 62,
            "val": 82,
            "psnr": 60,
            "ssim": 58,
            "edge": 58,
            "dice": 58,
            "epoch": 52,
        }
        for column in columns:
            self.model_tree.heading(column, text=headings[column])
            self.model_tree.column(column, width=widths[column], anchor="center")
        self.model_tree.column("#0", width=190)
        model_scroll = self.ttk.Scrollbar(
            model_tab,
            orient="vertical",
            command=self.model_tree.yview,
        )
        model_scroll_x = self.ttk.Scrollbar(
            model_tab,
            orient="horizontal",
            command=self.model_tree.xview,
        )
        self.model_tree.configure(
            yscrollcommand=model_scroll.set,
            xscrollcommand=model_scroll_x.set,
        )
        self.model_tree.grid(row=0, column=0, sticky="nsew")
        model_scroll.grid(row=0, column=1, sticky="ns")
        model_scroll_x.grid(row=1, column=0, sticky="ew")
        self.model_tree.bind("<<TreeviewSelect>>", self._model_selected)

        image_tab = self.ttk.Frame(notebook, style="Inner.TFrame")
        image_tab.rowconfigure(0, weight=1)
        image_tab.columnconfigure(0, weight=1)
        notebook.add(image_tab, text="Images")
        self.image_tree = self.ttk.Treeview(
            image_tab,
            columns=("index",),
            show="tree headings",
            height=16,
        )
        self.image_tree.heading("#0", text="Relative TIFF path")
        self.image_tree.heading("index", text="#")
        self.image_tree.column("#0", width=250)
        self.image_tree.column("index", width=44, anchor="center")
        image_scroll = self.ttk.Scrollbar(
            image_tab,
            orient="vertical",
            command=self.image_tree.yview,
        )
        self.image_tree.configure(yscrollcommand=image_scroll.set)
        self.image_tree.grid(row=0, column=0, sticky="nsew")
        image_scroll.grid(row=0, column=1, sticky="ns")
        self.image_tree.bind("<<TreeviewSelect>>", self._image_selected)
        parent.add(frame, weight=3)

    def _build_preview(self, parent: Any) -> None:
        frame = self.ttk.LabelFrame(parent, text="Network preview", padding=6)
        frame.rowconfigure(1, weight=1)
        frame.columnconfigure(0, weight=1)
        toolbar = self.ttk.Frame(frame, style="Inner.TFrame")
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        self.ttk.Label(
            toolbar,
            textvariable=self.preview_name_var,
            style="Card.TLabel",
        ).pack(side="left")
        self.ttk.Label(
            toolbar,
            textvariable=self.preview_index_var,
            style="InfoName.TLabel",
        ).pack(side="left", padx=(8, 0))
        self.ttk.Button(
            toolbar,
            text="Next",
            command=lambda: self._step_image(1),
        ).pack(side="right", padx=(3, 0))
        self.ttk.Button(
            toolbar,
            text="Previous",
            command=lambda: self._step_image(-1),
        ).pack(side="right", padx=3)
        self.ttk.Button(
            toolbar,
            text="Fit",
            command=lambda: self.preview.fit_to_window(),
        ).pack(side="right")
        self.ttk.Button(
            toolbar,
            text="100%",
            command=lambda: self.preview.actual_size(),
        ).pack(side="right", padx=3)
        self.ttk.Button(
            toolbar,
            text="+",
            width=3,
            command=lambda: self.preview.zoom_in(),
        ).pack(side="right")
        self.ttk.Button(
            toolbar,
            text="−",
            width=3,
            command=lambda: self.preview.zoom_out(),
        ).pack(side="right", padx=3)
        self.preview = ZoomableImageCanvas(frame, self.configuration)
        self.preview.grid(row=1, column=0, sticky="nsew")
        self.preview.bind_open(self.open_preview)
        self.preview.clear(
            "Select an input folder and a ranked AIR Trainer model."
        )
        parent.add(frame, weight=6)

    def _build_information(self, parent: Any) -> None:
        frame = self.ttk.LabelFrame(parent, text="Model comparison", padding=6)
        frame.rowconfigure(1, weight=1)
        frame.columnconfigure(0, weight=1)
        self.model_info = self.scrolledtext.ScrolledText(
            frame,
            wrap="word",
            width=38,
            height=18,
            font=(self.configuration["gui"]["mono_font"], 8),
            background=self.configuration["colors"]["log_background"],
            foreground=self.configuration["colors"]["text"],
            insertbackground=self.configuration["colors"]["text"],
            borderwidth=0,
            relief="flat",
        )
        self.model_info.grid(row=0, column=0, sticky="nsew", pady=(0, 6))
        self.model_info.configure(state="disabled")
        self.log_widget = self.scrolledtext.ScrolledText(
            frame,
            wrap="word",
            width=38,
            height=10,
            font=(self.configuration["gui"]["mono_font"], 8),
            background=self.configuration["colors"]["log_background"],
            foreground=self.configuration["colors"]["text"],
            insertbackground=self.configuration["colors"]["text"],
            borderwidth=0,
            relief="flat",
        )
        self.log_widget.grid(row=1, column=0, sticky="nsew")
        self.log_widget.configure(state="disabled")
        parent.add(frame, weight=3)

    def _build_bottom(self, parent: Any) -> None:
        metrics = self.ttk.LabelFrame(parent, text="System utilization", padding=4)
        metrics.grid(row=5, column=0, sticky="ew")
        metrics.rowconfigure(0, weight=1)
        for column in range(4):
            metrics.columnconfigure(column, weight=1, uniform="metrics")
        self.metric_graphs: Dict[str, Any] = {
            "gpu": MultiMetricGraph(metrics, "GPU", "gpu_curve", self.configuration),
            "vram": MultiMetricGraph(metrics, "VRAM", "vram_curve", self.configuration),
            "cpu": MetricGraph(metrics, "CPU", "cpu_curve", self.configuration),
            "ram": MetricGraph(metrics, "RAM", "ram_curve", self.configuration),
        }
        for column, key in enumerate(("gpu", "vram", "cpu", "ram")):
            self.metric_graphs[key].grid(
                row=0,
                column=column,
                sticky="nsew",
                padx=(0 if column == 0 else 3, 0),
            )

    def choose_input(self) -> None:
        selected = self.filedialog.askdirectory(
            initialdir=self.input_var.get() or os.getcwd()
        )
        if not selected:
            return
        self.input_var.set(selected)
        self.output_is_automatic = True
        self._scan_images_async()
        self._update_automatic_output()

    def choose_output(self) -> None:
        selected = self.filedialog.askdirectory(
            initialdir=self.output_var.get() or self.input_var.get() or os.getcwd()
        )
        if selected:
            self.output_var.set(selected)
            self.output_is_automatic = False

    def choose_model_root(self) -> None:
        selected = self.filedialog.askdirectory(
            initialdir=self.model_root_var.get() or os.getcwd()
        )
        if selected:
            self.model_root_var.set(selected)
            self._scan_models_async()

    def _mark_custom_output(self) -> None:
        self.output_is_automatic = False

    def _selected_gpu_ids(self) -> List[int]:
        """Return a thread-safe snapshot without reading Tk off-thread."""
        with self.gpu_lock:
            return list(self.selected_gpu_ids)

    def _gpu_changed(self) -> None:
        selected = sorted(
            gpu_id
            for gpu_id, variable in self.gpu_vars.items()
            if bool(variable.get())
        )
        with self.gpu_lock:
            self.selected_gpu_ids = list(selected)
        self.device_var.set(
            "CPU" if not selected else "CUDA: " + ",".join(map(str, selected))
        )
        self._maybe_auto_preview()

    def _selection_profile_changed(self, _event: Any = None) -> None:
        profile = self.selection_profile_var.get()
        self.configuration.setdefault("model_selection", {})[
            "selection_profile"
        ] = profile
        self.models = rank_models(self.models, profile)
        self._refresh_model_tree()
        first_item = next(iter(self.model_items), None)
        if first_item:
            self.model_tree.selection_set(first_item)
            self._model_selected()
        self.status_var.set(f"Selection profile: {profile}")

    def _update_preview_position(self) -> None:
        if not self.selected_image or not self.image_files:
            self.preview_index_var.set(f"0 / {len(self.image_files)}")
            return
        try:
            index = self.image_files.index(self.selected_image) + 1
        except ValueError:
            index = 0
        self.preview_index_var.set(f"{index} / {len(self.image_files)}")

    def _step_image(self, direction: int) -> None:
        if not self.image_files:
            return
        if self.selected_image in self.image_files:
            index = self.image_files.index(self.selected_image)
        else:
            index = 0
        index = max(0, min(len(self.image_files) - 1, index + direction))
        path = self.image_files[index]
        self.selected_image = path
        item_id = next(
            (key for key, value in self.image_items.items() if value == path),
            None,
        )
        if item_id:
            self.image_tree.selection_set(item_id)
            self.image_tree.see(item_id)
        self._update_preview_position()
        self._start_preview(path)

    def _scan_models_async(self) -> None:
        root = self.model_root_var.get().strip()
        profile = self.selection_profile_var.get()
        if not root:
            return
        self.status_var.set("Scanning models")

        def worker() -> None:
            records, errors = scan_models(
                root,
                selection_profile=profile,
            )
            self.messages.put(
                (
                    "models_scanned",
                    {"records": records, "errors": errors},
                )
            )

        threading.Thread(target=worker, daemon=True).start()

    def _scan_images_async(self) -> None:
        root = self.input_var.get().strip()
        if not root or not os.path.isdir(root):
            return
        self.status_var.set("Scanning images")
        output = self.output_var.get().strip()

        def worker() -> None:
            files = discover_tiffs(
                root,
                recursive=bool(self.configuration["application"]["recursive"]),
                excluded_roots=[output] if output else [],
            )
            self.messages.put(("images_scanned", files))

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_model_tree(self, _event: Any = None) -> None:
        for item in self.model_tree.get_children():
            self.model_tree.delete(item)
        self.model_items.clear()
        selected_filter = self.task_filter_var.get()
        task_order = ("denoising", "motion_artifact", "ring_artifact")
        for task in task_order:
            if selected_filter not in ("all", task):
                continue
            task_models = [record for record in self.models if record.task == task]
            if not task_models:
                continue
            parent_id = f"task:{task}"
            self.model_tree.insert(
                "",
                "end",
                iid=parent_id,
                text=_task_label(task),
                open=True,
            )
            for rank, record in enumerate(task_models, start=1):
                item_id = f"model:{len(self.model_items)}"
                self.model_items[item_id] = record
                self.model_tree.insert(
                    parent_id,
                    "end",
                    iid=item_id,
                    text=record.network_display_name,
                    values=(
                        rank,
                        _format_float(record.selection_score, 3),
                        _format_float(record.validation_loss, 6),
                        _format_float(record.psnr, 2),
                        _format_float(record.ssim, 4),
                        _format_float(record.edge_error, 4),
                        _format_float(record.mask_dice, 4),
                        record.epoch,
                    ),
                )

    def _refresh_image_tree(self) -> None:
        for item in self.image_tree.get_children():
            self.image_tree.delete(item)
        self.image_items.clear()
        root = self.input_var.get().strip()
        for index, path in enumerate(self.image_files, start=1):
            item_id = f"image:{index}"
            self.image_items[item_id] = path
            self.image_tree.insert(
                "",
                "end",
                iid=item_id,
                text=os.path.relpath(path, root),
                values=(index,),
            )

    def _model_selected(self, _event: Any = None) -> None:
        selection = self.model_tree.selection()
        if not selection or selection[0] not in self.model_items:
            return
        self.selected_model = self.model_items[selection[0]]
        record = self.selected_model
        self.model_var.set(
            f"{record.network_display_name} (epoch {record.epoch})"
        )
        self._set_model_info(record)
        self._update_automatic_output()
        self._maybe_auto_preview()

    def _image_selected(self, _event: Any = None) -> None:
        selection = self.image_tree.selection()
        if not selection or selection[0] not in self.image_items:
            return
        self.selected_image = self.image_items[selection[0]]
        self._update_preview_position()
        self._start_preview(self.selected_image)

    def _set_model_info(self, record: ModelRecord) -> None:
        profile = get_selection_profile(record.selection_profile)
        weights = ", ".join(
            f"{key}={value:+.2f}"
            for key, value in profile.weights.items()
        )
        lines = [
            f"Task: {_task_label(record.task)}",
            f"Network: {record.network_display_name}",
            f"Checkpoint type: {record.checkpoint_type}",
            f"Epoch: {record.epoch}",
            f"Selection profile: {record.selection_profile}",
            f"Selection score: {_format_float(record.selection_score, 4)}",
            f"Profile purpose: {profile.description}",
            f"Profile weights: {weights}",
            f"Best validation loss: {_format_float(record.validation_loss, 6)}",
            f"Last validation loss: {_format_float(record.last_validation, 6)}",
            f"Training PSNR: {_format_float(record.psnr, 3)} dB",
            f"Training SSIM: {_format_float(record.ssim, 4)}",
            f"Training MAE: {_format_float(record.mae, 6)}",
            f"Edge error: {_format_float(record.edge_error, 6)}",
            f"Gradient error: {_format_float(record.gradient_error, 6)}",
            f"Mask Dice: {_format_float(record.mask_dice, 4)}",
            f"Compatibility: {record.compatibility_status}",
            f"Loss: {record.loss_display_name}",
            f"Generator: {record.generator_name or 'not recorded'}",
            f"Dataset images: {record.dataset_count or 'not recorded'}",
            f"Base channels: {record.base_channels}",
            f"Training patch: {record.patch_size}",
            f"Batch/GPU: {record.batch_per_gpu}",
            f"Normalization: {record.normalization_policy or 'legacy'}",
            f"Provenance schema: {record.provenance_schema_version}",
            f"Saved: {record.saved_at}",
            "",
            "Checkpoint:",
            record.checkpoint_path,
        ]
        if record.checkpoint_network_hash and record.network_hash:
            lines.extend(
                [
                    "",
                    "Network hash:",
                    f"trained  {record.checkpoint_network_hash}",
                    f"current  {record.network_hash}",
                ]
            )
        self.model_info.configure(state="normal")
        self.model_info.delete("1.0", "end")
        self.model_info.insert("end", "\n".join(lines))
        self.model_info.configure(state="disabled")

    def _update_automatic_output(self) -> None:
        if not self.output_is_automatic:
            return
        root = self.input_var.get().strip()
        if not root or self.selected_model is None:
            return
        self.output_var.set(
            default_output_root(
                root,
                self.selected_model.task,
                self.configuration,
            )
        )

    def _maybe_auto_preview(self) -> None:
        if not bool(self.configuration["preview"].get("automatic_first_image", True)):
            return
        if self.selected_model is None or not self.image_files:
            return
        if self.batch_worker is not None and self.batch_worker.is_alive():
            return
        first = self.selected_image or self.image_files[0]
        self.selected_image = first
        item_id = next(
            (key for key, value in self.image_items.items() if value == first),
            None,
        )
        if item_id:
            self.image_tree.selection_set(item_id)
            self.image_tree.see(item_id)
        self._start_preview(first)

    def _start_preview(self, input_path: str) -> None:
        if self.selected_model is None:
            return
        if self.preview_worker is not None and self.preview_worker.is_alive():
            self.pending_preview = input_path
            self.status_var.set("Preview queued")
            return
        input_root = self.input_var.get().strip()
        model = self.selected_model
        gpu_ids = self._selected_gpu_ids()
        self.status_var.set("Generating preview")
        self.preview_name_var.set(os.path.basename(input_path))
        self._update_preview_position()

        def worker() -> None:
            try:
                engine = InferenceEngine(
                    parameter_file=self.parameter_file,
                    overrides=self.configuration,
                    log=lambda message: self.messages.put(("log", message)),
                )
                self.active_preview_engine = engine
                result = engine.preview(
                    input_path,
                    input_root,
                    model,
                    gpu_ids,
                )
                self.messages.put(
                    (
                        "preview_ready",
                        {
                            **result.metrics,
                            "preview_path": result.preview_path,
                        },
                    )
                )
            except Exception as exc:
                self.messages.put(("error", f"Preview failed: {exc}"))
            finally:
                self.active_preview_engine = None
                self.messages.put(("preview_done", input_path))

        self.preview_worker = threading.Thread(target=worker, daemon=True)
        self.preview_worker.start()

    def start_batch(self) -> None:
        if self.batch_worker is not None and self.batch_worker.is_alive():
            return
        input_root = self.input_var.get().strip()
        if not input_root or not os.path.isdir(input_root):
            self.messagebox.showerror("Missing input", "Select a valid TIFF folder.")
            return
        if self.selected_model is None:
            self.messagebox.showerror("Missing model", "Select a ranked model.")
            return
        output_root = self.output_var.get().strip() or None
        model = self.selected_model
        gpu_ids = self._selected_gpu_ids()
        self.started_monotonic = time.monotonic()
        self.start_var.set(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self.eta_var.set("Calculating")
        self.progress_var.set(f"0 / {len(self.image_files)}")
        self.status_var.set("Processing")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.progress.start()

        def callback(message_type: str, payload: Any) -> None:
            self.messages.put((message_type, payload))

        def worker() -> None:
            try:
                engine = InferenceEngine(
                    parameter_file=self.parameter_file,
                    overrides=self.configuration,
                    log=lambda message: self.messages.put(("log", message)),
                    message_callback=callback,
                )
                self.active_engine = engine
                engine.models = list(self.models)
                result = engine.process_folder(
                    input_root=input_root,
                    model=model,
                    output_root=output_root,
                    gpu_ids=gpu_ids,
                    selection_profile=self.selection_profile_var.get(),
                )
                self.messages.put(("batch_complete", result))
            except Exception as exc:
                self.messages.put(("error", f"Batch processing failed: {exc}"))
            finally:
                self.active_engine = None

        self.batch_worker = threading.Thread(target=worker, daemon=True)
        self.batch_worker.start()

    def stop_batch(self) -> None:
        if self.active_engine is not None:
            self.active_engine.stop()
        self.status_var.set("Controlled stop requested")
        self.stop_button.configure(state="disabled")

    def _start_monitor(self) -> None:
        def monitor() -> None:
            while not self.monitor_stop.is_set():
                metrics = collect_system_metrics(self._selected_gpu_ids())
                self.messages.put(("metrics", metrics))
                self.monitor_stop.wait(
                    float(self.configuration["gui"]["metric_interval_seconds"])
                )

        self.monitor_worker = threading.Thread(target=monitor, daemon=True)
        self.monitor_worker.start()

    def _append_log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_widget.configure(state="normal")
        self.log_widget.insert("end", f"[{stamp}] {message}\n")
        self.log_widget.see("end")
        self.log_widget.configure(state="disabled")

    def _handle_process_message(self, message_type: str, payload: Any) -> None:
        if message_type == "started" and isinstance(payload, dict):
            self.device_var.set(str(payload.get("device", "unknown")))
        elif message_type == "progress" and isinstance(payload, dict):
            processed = int(payload.get("processed", 0))
            total = int(payload.get("total", 0))
            self.progress_var.set(f"{processed} / {total}")
            self.current_file_var.set(
                os.path.basename(str(payload.get("current_file", "")))
            )
            self.eta_var.set(str(payload.get("estimated_end", "–")))
        elif message_type == "result" and isinstance(payload, dict):
            preview_path = str(payload.get("preview_path", ""))
            if os.path.isfile(preview_path):
                self.preview_path = preview_path
                self.preview_name_var.set(os.path.basename(preview_path))
                self.preview.load(preview_path, fit=True)
        elif message_type == "failed" and isinstance(payload, dict):
            self._append_log(str(payload.get("error", "Worker failed.")))

    def _poll_messages(self) -> None:
        try:
            while True:
                message_type, payload = self.messages.get_nowait()
                if message_type == "models_scanned":
                    self.models = list(payload["records"])
                    self._refresh_model_tree()
                    for error in payload["errors"]:
                        self._append_log(f"Model scan warning: {error}")
                    self.model_count_var.set(
                        f"{len(self.models)} model(s)"
                    )
                    self.status_var.set("Model scan complete")
                    if self.models:
                        self.task_filter_var.set("all")
                        self._refresh_model_tree()
                        first_item = next(iter(self.model_items), None)
                        if first_item:
                            self.model_tree.selection_set(first_item)
                            self._model_selected()
                elif message_type == "images_scanned":
                    self.image_files = list(payload)
                    self._refresh_image_tree()
                    self.input_count_var.set(
                        f"{len(self.image_files)} image(s)"
                    )
                    self.status_var.set("Image scan complete")
                    self._maybe_auto_preview()
                elif message_type == "preview_ready":
                    path = str(payload.get("preview_path", ""))
                    if os.path.isfile(path):
                        self.preview_path = path
                        self.preview.load(path, fit=True)
                        self._update_preview_position()
                        self.status_var.set("Preview ready")
                elif message_type == "preview_done":
                    self.preview_worker = None
                    pending = self.pending_preview
                    self.pending_preview = None
                    if pending and pending != payload:
                        self.root.after(25, lambda: self._start_preview(pending))
                elif message_type == "batch_complete":
                    self.progress.stop()
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    self.status_var.set("Batch complete")
                    self._append_log(
                        f"Batch complete: {payload.processed} processed, "
                        f"{payload.skipped} skipped."
                    )
                    self.output_var.set(payload.output_root)
                    self.output_is_automatic = False
                elif message_type == "metrics":
                    self.metric_graphs["gpu"].add_values(payload.get("gpu", {}))
                    self.metric_graphs["vram"].add_values(payload.get("vram", {}))
                    self.metric_graphs["cpu"].add_value(payload.get("cpu"))
                    self.metric_graphs["ram"].add_value(payload.get("ram"))
                elif message_type == "log":
                    self._append_log(str(payload))
                elif message_type == "error":
                    self.progress.stop()
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    self.status_var.set("Error")
                    self._append_log(str(payload))
                    self.messagebox.showerror("AIR Inference", str(payload))
                else:
                    self._handle_process_message(message_type, payload)
        except queue.Empty:
            pass
        if self.started_monotonic is not None and self.batch_worker is not None:
            if self.batch_worker.is_alive():
                elapsed = int(time.monotonic() - self.started_monotonic)
                start_text = datetime.fromtimestamp(
                    time.time() - elapsed
                ).strftime("%Y-%m-%d %H:%M:%S")
                runtime_text = (
                    f"{elapsed // 3600:02d}:"
                    f"{elapsed % 3600 // 60:02d}:"
                    f"{elapsed % 60:02d}"
                )
                self.start_var.set(f"{start_text} (+{runtime_text})")
        if not self.closing:
            self.root.after(100, self._poll_messages)

<<<<<<< HEAD
=======
    def _auto_batch_changed(self) -> None:
        enabled = bool(self.auto_batch_var.get())
        self.configuration["hardware"]["auto_batch"][
            "enabled"
        ] = enabled
        try:
            save_json_atomic(self.parameter_file, self.configuration)
        except OSError as exc:
            self._append_log(f"Could not save auto-batch choice: {exc}")
        self._append_log(
            "Inference auto-batch "
            + ("ON: calibrate/reuse a safe tile batch at next run."
               if enabled else "OFF: use the last compatible or "
               "configured tile batch; no new calibration.")
        )

>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    def open_settings(self) -> None:
        InferenceSettingsDialog(
            self.root,
            self.configuration,
            self.parameter_file,
            self._settings_saved,
        )

    def _settings_saved(self, configuration: Dict[str, Any]) -> None:
        self.configuration = configuration
<<<<<<< HEAD
=======
        self.auto_batch_var.set(bool(configuration["hardware"]
            ["auto_batch"].get("enabled", True)))
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        apply_ttk_theme(self.root, configuration)
        self.header_icon.apply_theme(configuration)
        self.preview.apply_theme(configuration)
        self.progress.apply_theme(configuration)
        for graph in self.metric_graphs.values():
            graph.apply_theme(configuration)
<<<<<<< HEAD
=======
        for widget in (self.model_info, self.log_widget):
            widget.configure(
                background=configuration["colors"]["log_background"],
                foreground=configuration["colors"]["text"],
                insertbackground=configuration["colors"]["text"],
            )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        self._append_log("Inference settings saved and applied.")

    def open_help(self) -> None:
        page = os.path.join(documentation_root(), "inference_overview.html")
        webbrowser.open_new_tab(f"file://{os.path.abspath(page)}")

    def open_output(self) -> None:
        path = self.output_var.get().strip()
        if path and os.path.isdir(path):
            _open_path(path)

    def open_preview(self, _event: Any = None) -> None:
        if self.preview_path and os.path.isfile(self.preview_path):
            _open_path(self.preview_path)

    def close(self) -> None:
        self.closing = True
        self.monitor_stop.set()
        if self.active_engine is not None:
            self.active_engine.stop()
        if self.active_preview_engine is not None:
            self.active_preview_engine.stop()
        workers_alive = (
            self.batch_worker is not None
            and self.batch_worker.is_alive()
        ) or (
            self.preview_worker is not None
            and self.preview_worker.is_alive()
        )
        if workers_alive:
            self.root.after(200, self._finish_close)
            return
        self.root.destroy()

    def _finish_close(self) -> None:
        workers_alive = (
            self.batch_worker is not None
            and self.batch_worker.is_alive()
        ) or (
            self.preview_worker is not None
            and self.preview_worker.is_alive()
        )
        if workers_alive:
            self.root.after(200, self._finish_close)
            return
        self.root.destroy()


def launch_gui(parameter_file: Optional[str] = None) -> None:
    """Start AIR Inference Studio without importing torch."""
    import tkinter as tk

    root = tk.Tk()
    InferenceApp(root, parameter_file or default_parameter_file())
    root.mainloop()
