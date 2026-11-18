"""Compact graphical front end for the modular restoration trainer."""

from __future__ import annotations

import copy
import importlib
import multiprocessing as mp
import os
import queue
import shutil
import stat
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from air_trainer.config.manager import (
    deep_merge,
    load_configuration,
    save_json_atomic,
)
from air_trainer.constants import (
    DATA_MODE_EXISTING,
    DATA_MODE_EXISTING_GENERATE,
    DATA_MODE_GENERATE,
    DATA_MODE_LABELS,
    EXISTING_DATA_MODES,
    GENERATION_DATA_MODES,
    TASK_DENOISING,
    TASK_LABELS,
)
from air_trainer.core.dataset_index import (
    scan_training_records,
    scan_training_sources,
)
from air_trainer.core.paths import (
    build_dataset_paths,
    build_output_paths,
    default_parameter_file,
    documentation_root,
    plugin_root,
    project_root,
)
from air_trainer.core.plugin_registry import (
    PluginRecord,
    discover_all_plugins,
    generator_default_parameters,
    loss_default_parameters,
)
from air_trainer.core.system_metrics import (
    available_gpu_descriptions,
    collect_system_metrics,
)
from air_core.gui.graphs import (
    AutonomousParameterGraph,
    HardwareParameterGraph,
    LossGraph,
    MetricGraph,
    MultiMetricGraph,
    NetworkTrainingParameterGraph,
)
from air_trainer.gui.settings import SettingsDialog
from air_core.gui.appearance import apply_launcher_appearance
from air_core.gui.style import apply_ttk_theme
from air_core.gui.widgets import KnightRiderProgressBar
from air_trainer.gui.widgets import PngHeaderIcon
from air_trainer.training.controller import training_controller_process_entry
from air_trainer.version import APP_NAME, APP_TITLE, APP_VERSION


class TrainingApp:
    """Tkinter application with a non-CUDA GUI process."""

    def __init__(self, root: Any) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, scrolledtext, ttk
        from PIL import ImageTk

        self.tk = tk
        self.ttk = ttk
        self.filedialog = filedialog
        self.messagebox = messagebox
        self.scrolledtext = scrolledtext
        self.ImageTk = ImageTk
        self.root = root
        self.parameter_path = default_parameter_file()
        self.configuration = load_configuration(self.parameter_path)
        apply_launcher_appearance(self.configuration)
        self.generators: List[PluginRecord] = []
        self.networks: List[PluginRecord] = []
        self.losses: List[PluginRecord] = []
        self.plugin_errors: List[str] = []
        self._discover_plugins()
        self._ensure_plugin_defaults(save=True)

        gui = self.configuration["gui"]
        self.root.title(APP_NAME)
        self.root.geometry(
            f"{int(gui['window_width'])}x{int(gui['window_height'])}"
        )
        self.root.minsize(
            int(gui["minimum_width"]),
            int(gui["minimum_height"]),
        )
        try:
            if sys.platform.startswith("win"):
                self.root.state("zoomed")
            else:
                self.root.attributes("-zoomed", True)
        except Exception:
            self.root.geometry(
                f"{self.root.winfo_screenwidth()}x"
                f"{self.root.winfo_screenheight()}"
            )
        self.style = apply_ttk_theme(self.root, self.configuration)

        self.messages: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self.stop_event = threading.Event()
        self.monitor_stop_event = threading.Event()
        self.worker: Optional[threading.Thread] = None
        self.monitor_worker: Optional[threading.Thread] = None
        self.active_process: Optional[Any] = None
        self.active_process_stop_event: Optional[Any] = None
        self.active_control_queue: Optional[Any] = None
        self.process_lock = threading.Lock()
        self.closing = False
        self.preview_path = ""
        self.preview_photo: Any = None
        self.preview_resize_job: Any = None
        self.run_started_at: Optional[float] = None
        self.run_started_text = "–"
        self.runtime_job: Any = None
        self.dataset_open_paths: List[str] = []
        self.training_csv_path = ""

        self.available_gpus = available_gpu_descriptions()
        self.gpu_selection_lock = threading.Lock()
        self.selected_gpu_ids = [item[0] for item in self.available_gpus]
        self.gpu_vars: Dict[int, Any] = {
            index: tk.BooleanVar(value=True)
            for index, _name in self.available_gpus
        }

        self.work_var = tk.StringVar(
            value=os.path.join(project_root(), "training_runs")
        )
        self.dataset_var = tk.StringVar(value="")
        self.real_var = tk.StringVar(value="")
        self.parameter_var = tk.StringVar(value=self.parameter_path)
        self.task_var = tk.StringVar(value=TASK_LABELS[TASK_DENOISING])
        default_mode = str(
            self.configuration["application"].get(
                "default_data_mode",
                DATA_MODE_GENERATE,
            )
        )
        if default_mode not in DATA_MODE_LABELS:
            default_mode = DATA_MODE_GENERATE
        self.data_mode_var = tk.StringVar(
            value=DATA_MODE_LABELS[default_mode]
        )
        self.generator_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Ready")
        self.cycle_var = tk.StringVar(value="–")
        self.phase_var = tk.StringVar(value="Ready")
        self.start_time_var = tk.StringVar(value="–")
        self.dataset_count_var = tk.StringVar(value="0")
        self.current_model_var = tk.StringVar(value="–")
        self.best_model_var = tk.StringVar(value="–")
        self.preview_name_var = tk.StringVar(
            value="No network output yet"
        )
        self.network_vars: Dict[str, Any] = {}
        self.network_checkbuttons: List[Any] = []
        self.loss_vars: Dict[str, Any] = {}
        self.loss_checkbuttons: List[Any] = []
        self.control_widgets: List[Any] = []
        training = self.configuration["training"]
        self.autonomous_var = tk.BooleanVar(
            value=bool(self.configuration["adaptive"]["enabled"])
        )
        self.auto_batch_var = tk.BooleanVar(
            value=bool(self.configuration["hardware"]
                       ["auto_batch"]["enabled"])
        )
        self.manual_lr_var = tk.StringVar(value=str(training["learning_rate"]))
        self.manual_wd_var = tk.StringVar(value=str(training["weight_decay"]))
        self.manual_batch_var = tk.StringVar(
            value=str(self.configuration["hardware"]["batch_per_gpu"])
        )
        self.runtime_control_path = ""

        self._build_widgets()
        self._refresh_task_plugins()
        self._apply_native_colors()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_job = self.root.after(100, self._poll_messages)
        self._start_system_monitor()
        for error in self.plugin_errors:
            self._append_log(f"Plug-in warning: {error}")

    def _discover_plugins(self) -> None:
        importlib.invalidate_caches()
        roots = [project_root(), plugin_root()]
        generators, networks, losses, errors = discover_all_plugins(roots)
        self.generators = generators
        self.networks = networks
        self.losses = losses
        self.plugin_errors = errors

    def _ensure_plugin_defaults(self, save: bool) -> None:
        parameters = self.configuration.setdefault("generator", {}).setdefault(
            "parameters",
            {},
        )
        changed = False
        for record in self.generators:
            try:
                defaults = generator_default_parameters(record)
            except Exception as exc:
                self.plugin_errors.append(
                    f"{record.display_name}: generator defaults: {exc}"
                )
                continue
            current = parameters.get(record.name, {})
            merged = deep_merge(defaults, current if isinstance(current, dict) else {})
            if merged != current:
                parameters[record.name] = merged
                changed = True
        loss_parameters = self.configuration.setdefault("loss", {}).setdefault(
            "parameters",
            {},
        )
        for record in self.losses:
            try:
                defaults = loss_default_parameters(record)
            except Exception as exc:
                self.plugin_errors.append(
                    f"{record.display_name}: loss defaults: {exc}"
                )
                continue
            current = loss_parameters.get(record.name, {})
            merged = deep_merge(
                defaults,
                current if isinstance(current, dict) else {},
            )
            if merged != current:
                loss_parameters[record.name] = merged
                changed = True
        if save and changed:
            save_json_atomic(self.parameter_path, self.configuration)

    def _build_widgets(self) -> None:
        ttk = self.ttk
        container = ttk.Frame(self.root, padding=8)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(4, weight=1)
        container.rowconfigure(
            6,
            weight=0,
            minsize=int(self.configuration["gui"]["system_row_height"]),
        )

        self.header_frame = ttk.Frame(
            container,
            style="Header.TFrame",
            padding=(12, 4),
            height=int(self.configuration["gui"].get("header_height", 66)),
        )
        header = self.header_frame
        header.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        header.grid_propagate(False)
        # Match the Inference header: icon, title, right-aligned actions.
        header.columnconfigure(1, weight=1)
        self.header_icon = PngHeaderIcon(header, self.configuration)
        self.header_icon.grid(row=0, column=0, rowspan=2, padx=(0, 10))
        if not bool(self.configuration["gui"].get("show_header_icon", True)):
            self.header_icon.grid_remove()
        ttk.Label(
            header,
            text=APP_NAME,
            style="CompactTitle.TLabel",
        ).grid(row=0, column=1, sticky="sw")
        self.help_button = ttk.Button(
            header, text="Help", command=self.open_help,
        )
        self.help_button.grid(row=0, column=3, rowspan=2, padx=(4, 0))
        self.settings_button = ttk.Button(
            header, text="Settings", command=self.open_settings,
        )
        self.settings_button.grid(row=0, column=4, rowspan=2, padx=(6, 0))

        controls = ttk.Frame(
            container,
            style="Card.TFrame",
            padding=8,
        )
        controls.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        for column in range(9):
            controls.columnconfigure(column, weight=1 if column in (1, 3) else 0)

        ttk.Label(controls, text="Task", style="Card.TLabel").grid(
            row=0,
            column=0,
            sticky="w",
            padx=(0, 5),
        )
        self.task_combo = ttk.Combobox(
            controls,
            textvariable=self.task_var,
            state="readonly",
            values=list(TASK_LABELS.values()),
            width=18,
        )
        self.task_combo.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.task_combo.bind("<<ComboboxSelected>>", self._task_changed)
        self.control_widgets.append(self.task_combo)

        ttk.Label(controls, text="Data", style="Card.TLabel").grid(
            row=0,
            column=2,
            sticky="w",
            padx=(0, 5),
        )
        self.data_mode_combo = ttk.Combobox(
            controls,
            textvariable=self.data_mode_var,
            state="readonly",
            values=list(DATA_MODE_LABELS.values()),
            width=22,
        )
        self.data_mode_combo.grid(row=0, column=3, sticky="ew", padx=(0, 8))
        self.data_mode_combo.bind(
            "<<ComboboxSelected>>",
            self._data_mode_changed,
        )
        self.control_widgets.append(self.data_mode_combo)

        ttk.Label(controls, text="Generator", style="Card.TLabel").grid(
            row=0,
            column=4,
            sticky="w",
            padx=(0, 5),
        )
        self.generator_combo = ttk.Combobox(
            controls,
            textvariable=self.generator_var,
            state="readonly",
            width=25,
        )
        self.generator_combo.grid(row=0, column=5, sticky="ew", padx=(0, 8))
        self.control_widgets.append(self.generator_combo)

        self.refresh_button = ttk.Button(
            controls,
            text="Reload plug-ins",
            command=self.refresh_plugins,
        )
        self.refresh_button.grid(row=0, column=6, sticky="ew", padx=(0, 6))
        self.control_widgets.append(self.refresh_button)
        # Help is in the top header, alongside Settings.

        self._path_row(
            controls,
            1,
            "Output",
            self.work_var,
            self.choose_work_directory,
            0,
        )
        self._path_row(
            controls,
            2,
            "Training data",
            self.dataset_var,
            self.choose_dataset_directory,
            0,
        )
        self._path_row(
            controls,
            3,
            "Real data for preview",
            self.real_var,
            self.choose_real_directory,
            0,
        )
        self._path_row(
            controls,
            4,
            "Parameter file",
            self.parameter_var,
            self.choose_parameter_file,
            0,
        )

        selection_row = ttk.Frame(controls, style="Card.TFrame")
        selection_row.grid(
            row=1,
            column=4,
            columnspan=4,
            rowspan=4,
            sticky="nsew",
            padx=(10, 0),
        )
        selection_row.columnconfigure(0, weight=2)
        selection_row.columnconfigure(1, weight=2)
        selection_row.columnconfigure(2, weight=1)
        selection_row.columnconfigure(3, weight=0)

        self.network_box = ttk.LabelFrame(
            selection_row,
            text="CNN selection",
            padding=(6, 3),
        )
        self.network_box.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        self.loss_box = ttk.LabelFrame(
            selection_row,
            text="Loss selection · benchmark one or more",
            padding=(6, 3),
        )
        self.loss_box.grid(row=0, column=1, sticky="nsew", padx=(0, 5))
        self.loss_box.columnconfigure(0, weight=1)
        self.loss_box.columnconfigure(1, weight=1)
        self.loss_hint = ttk.Label(
            self.loss_box,
            text=(
                "Each selected CNN is trained once with every selected "
                "task-compatible loss."
            ),
            style="InfoName.TLabel",
            wraplength=420,
            justify="left",
        )
        self.loss_hint.grid(
            row=99,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(4, 0),
        )

        self.gpu_box = ttk.LabelFrame(
            selection_row,
            text="GPU selection",
            padding=(6, 3),
        )
        self.gpu_box.grid(row=0, column=2, sticky="nsew", padx=(0, 5))
        if self.available_gpus:
            for row, (gpu_id, gpu_name) in enumerate(self.available_gpus):
                short_name = gpu_name if len(gpu_name) <= 24 else (
                    gpu_name[:21] + "..."
                )
                self.ttk.Checkbutton(
                    self.gpu_box,
                    text=f"{gpu_id}: {short_name}",
                    variable=self.gpu_vars[gpu_id],
                    command=self._gpu_selection_changed,
                ).grid(row=row, column=0, sticky="w")
        else:
            ttk.Label(
                self.gpu_box,
                text="CPU mode",
                style="Card.TLabel",
            ).grid(row=0, column=0, sticky="w")

        actions = ttk.Frame(selection_row, style="Card.TFrame")
        actions.grid(row=0, column=3, sticky="ns")
        self.start_button = ttk.Button(
            actions,
            text="Start training",
            command=self.start,
            style="Accent.TButton",
        )
        self.start_button.pack(fill="x")
        self.stop_button = ttk.Button(
            actions,
            text="Controlled stop",
            command=self.cancel,
            state="disabled",
            style="Danger.TButton",
        )
        self.stop_button.pack(fill="x", pady=(5, 0))
        # Settings is in the top header; training controls stay here.

        # Prominent and always-visible strategy controls, separate from
        # the scientific comparison settings and GPU selectors.
        strategy = ttk.LabelFrame(
            actions, text="Training strategy", padding=(6, 4)
        )
        strategy.pack(fill="x", pady=(8, 0))
        ttk.Checkbutton(
            strategy,
            text="Autonomous training",
            variable=self.autonomous_var,
            command=self._training_mode_changed,
        ).pack(anchor="w")
        ttk.Checkbutton(
            strategy,
            text="Automatic batch sizing",
            variable=self.auto_batch_var,
            command=self._auto_batch_changed,
        ).pack(anchor="w", pady=(3, 0))
        self.manual_controls = ttk.Frame(strategy)
        for index, (title, variable) in enumerate((
            ("Learning rate", self.manual_lr_var),
            ("Weight decay", self.manual_wd_var),
            ("Batch / GPU", self.manual_batch_var),
        )):
            ttk.Label(self.manual_controls, text=title).grid(
                row=index, column=0, sticky="w", padx=(0, 4)
            )
            field = ttk.Entry(
                self.manual_controls, textvariable=variable, width=12
            )
            field.grid(row=index, column=1, sticky="ew", pady=1)
            field.bind("<Return>", self._manual_control_entered)
            field.bind("<FocusOut>", self._manual_control_entered)
        self.apply_manual_button = ttk.Button(
            self.manual_controls,
            text="Apply at next epoch",
            command=self._publish_training_controls,
        )
        self.apply_manual_button.grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(4, 0)
        )
        self._refresh_manual_visibility()

        info_card = ttk.Frame(
            container,
            style="Card.TFrame",
            padding=(8, 5),
        )
        info_card.grid(row=2, column=0, sticky="ew", pady=(0, 5))
        info_values = (
            ("Round", self.cycle_var),
            ("Phase", self.phase_var),
            ("Start / runtime", self.start_time_var),
            ("Datasets", self.dataset_count_var),
            ("Active CNN", self.current_model_var),
            ("Best CNN", self.best_model_var),
        )
        self.info_cells: Dict[str, Any] = {}
        for column, (title, variable) in enumerate(info_values):
            info_card.columnconfigure(column, weight=1, uniform="info")
            cell = self._add_info_cell(info_card, column, title, variable)
            self.info_cells[title] = cell
        self._bind_clickable(
            self.info_cells["Datasets"],
            self.open_dataset_folders,
        )

        self.progress = KnightRiderProgressBar(container, self.configuration)
        self.progress.grid(row=3, column=0, sticky="ew", pady=(0, 5))

        main = ttk.Panedwindow(container, orient="horizontal")
        main.grid(row=4, column=0, sticky="nsew", pady=(0, 5))
        left = ttk.Panedwindow(main, orient="vertical")
        main.add(left, weight=3)

        preview_frame = ttk.LabelFrame(
            left,
            text="Network output / preview",
            padding=6,
        )
        preview_frame.rowconfigure(1, weight=1)
        preview_frame.columnconfigure(0, weight=1)
        ttk.Label(
            preview_frame,
            textvariable=self.preview_name_var,
            style="Card.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 4))
        self.preview_label = self.tk.Label(
            preview_frame,
            text="Preview appears after the first validation.",
            anchor="center",
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
        )
        self.preview_label.grid(row=1, column=0, sticky="nsew")
        self.preview_label.bind("<Configure>", self._schedule_preview_resize)
        self.preview_label.bind("<Button-1>", self.open_preview)
        self.preview_label.configure(cursor="hand2")
        left.add(preview_frame, weight=5)

        log_frame = ttk.LabelFrame(left, text="Live log", padding=5)
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.log_widget = self.scrolledtext.ScrolledText(
            log_frame,
            wrap="word",
            height=6,
            font=(str(self.configuration["gui"]["mono_font"]), 8),
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
        )
        self.log_widget.grid(row=0, column=0, sticky="nsew")
        self.log_widget.configure(state="disabled")
        left.add(log_frame, weight=1)

        right = ttk.Frame(main, style="Inner.TFrame")
        self.right_dashboard = right
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=2, minsize=130)
        right.rowconfigure(
            1,
            weight=4,
            minsize=int(
                self.configuration["gui"].get(
                    "validation_graph_min_height",
                    210,
                )
            ),
        )
        right.rowconfigure(
            2,
            weight=3,
            minsize=int(
                self.configuration["gui"].get(
                    "hyperparameter_graph_min_height",
                    180,
                )
            ),
        )
        main.add(right, weight=2)
        ranking_frame = ttk.LabelFrame(
            right,
            text="CNN comparison",
            padding=5,
        )
        ranking_frame.rowconfigure(0, weight=1)
        ranking_frame.columnconfigure(0, weight=1)
        columns = (
            "rank",
            "model",
            "loss",
            "epoch",
            "val",
            "psnr",
            "ssim",
            "samples",
            "batch",
        )
        self.model_tree = ttk.Treeview(
            ranking_frame,
            columns=columns,
            show="headings",
            height=6,
        )
        headings = {
            "rank": "#",
            "model": "CNN",
            "loss": "Loss",
            "epoch": "Epoch",
            "val": "Val Loss",
            "psnr": "PSNR",
            "ssim": "SSIM",
            "samples": "Samples",
            "batch": "Batch/GPU",
        }
        widths = {
            "rank": 32,
            "model": 130,
            "loss": 135,
            "epoch": 52,
            "val": 74,
            "psnr": 54,
            "ssim": 54,
            "samples": 76,
            "batch": 68,
        }
        for column in columns:
            self.model_tree.heading(column, text=headings[column])
            self.model_tree.column(
                column,
                width=widths[column],
                anchor="w" if column == "model" else "center",
            )
        self.model_tree.grid(row=0, column=0, sticky="nsew")
        model_scroll = ttk.Scrollbar(
            ranking_frame,
            orient="horizontal",
            command=self.model_tree.xview,
        )
        model_scroll.grid(row=1, column=0, sticky="ew")
        self.model_tree.configure(xscrollcommand=model_scroll.set)
        ranking_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            pady=(0, 4),
        )

        loss_frame = ttk.LabelFrame(right, text="Validation loss", padding=4)
        loss_frame.rowconfigure(0, weight=1)
        loss_frame.columnconfigure(0, weight=1)
        self.loss_graph = LossGraph(loss_frame, self.configuration)
        self.loss_graph.grid(row=0, column=0, sticky="nsew")
        self.loss_graph.bind_open(self.open_training_csv_readonly)
        loss_frame.grid(
            row=1,
            column=0,
            sticky="nsew",
            pady=(0, 4),
        )

        parameter_frame = ttk.LabelFrame(
            right,
            text="Training and adaptive parameters",
            padding=4,
        )
        parameter_frame.rowconfigure(0, weight=1)
        parameter_frame.columnconfigure(0, weight=1)
        self.parameter_notebook = ttk.Notebook(parameter_frame)
        self.parameter_notebook.grid(row=0, column=0, sticky="nsew")

        network_tab = ttk.Frame(
            self.parameter_notebook,
            style="Inner.TFrame",
        )
        hardware_tab = ttk.Frame(
            self.parameter_notebook,
            style="Inner.TFrame",
        )
        autonomous_tab = ttk.Frame(
            self.parameter_notebook,
            style="Inner.TFrame",
        )
        for tab in (network_tab, hardware_tab, autonomous_tab):
            tab.rowconfigure(0, weight=1)
            tab.columnconfigure(0, weight=1)
        self.parameter_notebook.add(network_tab, text="Network training")
        self.parameter_notebook.add(hardware_tab, text="Hardware")
        self.parameter_notebook.add(autonomous_tab, text="Autonomous")

        self.network_parameter_graph = NetworkTrainingParameterGraph(
            network_tab,
            self.configuration,
        )
        self.network_parameter_graph.grid(
            row=0,
            column=0,
            sticky="nsew",
        )
        self.hardware_parameter_graph = HardwareParameterGraph(
            hardware_tab,
            self.configuration,
        )
        self.hardware_parameter_graph.grid(
            row=0,
            column=0,
            sticky="nsew",
        )
        self.autonomous_parameter_graph = AutonomousParameterGraph(
            autonomous_tab,
            self.configuration,
        )
        self.autonomous_parameter_graph.grid(
            row=0,
            column=0,
            sticky="nsew",
        )
        parameter_frame.grid(row=2, column=0, sticky="nsew")

        metrics_frame = ttk.LabelFrame(
            container,
            text="System utilization · all detected GPUs",
            padding=4,
        )
        metrics_frame.grid(row=6, column=0, sticky="nsew")
        metrics_frame.configure(
            height=int(self.configuration["gui"]["system_row_height"])
        )
        metrics_frame.grid_propagate(False)
        metrics_frame.rowconfigure(0, weight=1)
        for column in range(4):
            metrics_frame.columnconfigure(column, weight=1, uniform="metrics")
        specs = (
            ("gpu", "GPU", "gpu_curve"),
            ("vram", "VRAM", "vram_curve"),
            ("cpu", "CPU", "cpu_curve"),
            ("ram", "RAM", "ram_curve"),
        )
        self.metric_graphs: Dict[str, Any] = {}
        for column, (key, title, color_key) in enumerate(specs):
            if key in {"gpu", "vram"}:
                graph = MultiMetricGraph(
                    metrics_frame,
                    title,
                    color_key,
                    self.configuration,
                )
            else:
                graph = MetricGraph(
                    metrics_frame,
                    title,
                    color_key,
                    self.configuration,
                )
            graph.grid(
                row=0,
                column=column,
                sticky="nsew",
                padx=(0 if column == 0 else 3, 0),
            )
            self.metric_graphs[key] = graph

    def _path_row(
        self,
        parent: Any,
        row: int,
        title: str,
        variable: Any,
        command: Any,
        start_column: int,
    ) -> None:
        self.ttk.Label(
            parent,
            text=title,
            style="Card.TLabel",
        ).grid(
            row=row,
            column=start_column,
            sticky="w",
            padx=(0, 5),
            pady=2,
        )
        entry = self.ttk.Entry(parent, textvariable=variable)
        entry.grid(
            row=row,
            column=start_column + 1,
            columnspan=2,
            sticky="ew",
            pady=2,
        )
        button = self.ttk.Button(parent, text="…", width=3, command=command)
        button.grid(
            row=row,
            column=start_column + 3,
            sticky="w",
            padx=(5, 0),
            pady=2,
        )
        self.control_widgets.extend((entry, button))
        if title == "Training data":
            self.dataset_entry = entry
            self.dataset_button = button
        elif title == "Real data for preview":
            self.real_entry = entry
            self.real_button = button

    def _add_info_cell(
        self,
        parent: Any,
        column: int,
        title: str,
        variable: Any,
    ) -> Any:
        cell = self.ttk.Frame(parent, style="Inner.TFrame", padding=(6, 1))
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
        return cell

    def _bind_clickable(self, widget: Any, callback: Any) -> None:
        """Bind a click handler to a container and all current children."""
        widgets = [widget, *widget.winfo_children()]
        for item in widgets:
            item.bind("<Button-1>", callback)
            try:
                item.configure(cursor="hand2")
            except Exception:
                pass

    def _selected_task(self) -> str:
        label = self.task_var.get()
        for key, value in TASK_LABELS.items():
            if value == label:
                return key
        return TASK_DENOISING

    def _selected_data_mode(self) -> str:
        label = self.data_mode_var.get()
        for key, value in DATA_MODE_LABELS.items():
            if value == label:
                return key
        return DATA_MODE_GENERATE

    def _task_changed(self, _event: Any = None) -> None:
        self._refresh_task_plugins()

    def _data_mode_changed(self, _event: Any = None) -> None:
        self._refresh_task_plugins()

    def _refresh_task_plugins(self) -> None:
        task = self._selected_task()
        data_mode = self._selected_data_mode()
        supported_generators = [
            record for record in self.generators if record.supports(task)
        ]
        generator_labels = [record.label for record in supported_generators]
        self.generator_combo.configure(values=generator_labels)
        current_generator = self._generator_by_label(self.generator_var.get())
        if current_generator not in supported_generators:
            self.generator_var.set(
                generator_labels[0] if generator_labels else ""
            )
        generator_state = (
            "readonly" if data_mode in GENERATION_DATA_MODES else "disabled"
        )
        self.generator_combo.configure(state=generator_state)
        dataset_state = (
            "normal" if data_mode in EXISTING_DATA_MODES else "disabled"
        )
        self.dataset_entry.configure(state=dataset_state)
        self.dataset_button.configure(state=dataset_state)

        self._rebuild_loss_checks(task)
        self._rebuild_network_checks(task)

    def _rebuild_loss_checks(self, task: str) -> None:
        """Build multi-select loss controls for the current task."""
        for widget in self.loss_checkbuttons:
            widget.destroy()
        self.loss_checkbuttons.clear()
        supported = [record for record in self.losses if record.supports(task)]
        existing = {
            name: bool(variable.get())
            for name, variable in self.loss_vars.items()
        }
        default_name = str(
            self.configuration.get("loss", {})
            .get("default_by_task", {})
            .get(task, "")
        )
        self.loss_vars = {}
        for index, record in enumerate(supported):
            selected = existing.get(
                record.name,
                record.name == default_name,
            )
            if not any(existing.values()) and not default_name and index == 0:
                selected = True
            variable = self.tk.BooleanVar(value=selected)
            self.loss_vars[record.name] = variable
            button = self.ttk.Checkbutton(
                self.loss_box,
                text=record.display_name,
                variable=variable,
            )
            button.grid(
                row=index // 2,
                column=index % 2,
                sticky="w",
                padx=(0, 6),
            )
            self.loss_checkbuttons.append(button)

    def _rebuild_network_checks(self, task: str) -> None:
        for widget in self.network_checkbuttons:
            widget.destroy()
        self.network_checkbuttons.clear()
        supported = [record for record in self.networks if record.supports(task)]
        existing = {
            name: bool(variable.get())
            for name, variable in self.network_vars.items()
        }
        self.network_vars = {}
        for index, record in enumerate(supported):
            variable = self.tk.BooleanVar(value=existing.get(record.name, True))
            self.network_vars[record.name] = variable
            button = self.ttk.Checkbutton(
                self.network_box,
                text=record.display_name,
                variable=variable,
            )
            button.grid(
                row=index // 2,
                column=index % 2,
                sticky="w",
                padx=(0, 6),
            )
            self.network_checkbuttons.append(button)

    def _generator_by_label(self, label: str) -> Optional[PluginRecord]:
        for record in self.generators:
            if record.label == label:
                return record
        return None

    def _selected_losses(self) -> List[PluginRecord]:
        """Return all checked loss plug-ins compatible with the task."""
        task = self._selected_task()
        selected: List[PluginRecord] = []
        for record in self.losses:
            variable = self.loss_vars.get(record.name)
            if record.supports(task) and variable is not None:
                if bool(variable.get()):
                    selected.append(record)
        return selected

    def _selected_networks(self) -> List[PluginRecord]:
        task = self._selected_task()
        selected: List[PluginRecord] = []
        for record in self.networks:
            variable = self.network_vars.get(record.name)
            if record.supports(task) and variable is not None:
                if bool(variable.get()):
                    selected.append(record)
        return selected

    def refresh_plugins(self) -> None:
        """Rescan generator, network and loss sources and retain selections."""
        selected = self._generator_by_label(self.generator_var.get())
        previous_name = selected.name if selected is not None else ""
        self._discover_plugins()
        self._ensure_plugin_defaults(save=True)
        if previous_name:
            for record in self.generators:
                if record.name == previous_name:
                    self.generator_var.set(record.label)
                    break
        self._refresh_task_plugins()
        self._append_log(
            f"Plug-ins rescanned: {len(self.generators)} generators, "
            f"{len(self.networks)} CNNs and {len(self.losses)} losses. "
            "Updated source files apply to future training workers."
        )
        for error in self.plugin_errors:
            self._append_log(f"Plugin warning: {error}")

    def choose_work_directory(self) -> None:
        selected = self.filedialog.askdirectory(
            initialdir=self.work_var.get() or project_root()
        )
        if selected:
            self.work_var.set(selected)

    def choose_dataset_directory(self) -> None:
        selected = self.filedialog.askdirectory(
            initialdir=self.dataset_var.get() or project_root()
        )
        if selected:
            self.dataset_var.set(selected)

    def choose_real_directory(self) -> None:
        selected = self.filedialog.askdirectory(
            initialdir=self.real_var.get() or project_root()
        )
        if selected:
            self.real_var.set(selected)

    def choose_parameter_file(self) -> None:
        selected = self.filedialog.askopenfilename(
            initialdir=os.path.dirname(self.parameter_path),
            filetypes=[("JSON", "*.json"), ("All files", "*")],
        )
        if not selected:
            return
        try:
            configuration = load_configuration(selected)
        except Exception as exc:
            self.messagebox.showerror("Parameter file", str(exc))
            return
        self.parameter_path = os.path.abspath(selected)
        self.parameter_var.set(self.parameter_path)
        self.configuration = configuration
        self._ensure_plugin_defaults(save=True)
        self._apply_configuration(self.configuration)
        self._append_log(f"Parameter file loaded: {self.parameter_path}")

    def open_settings(self) -> None:
        SettingsDialog(
            self.root,
            self.configuration,
            self.parameter_path,
            self.generators,
            self.losses,
            self._apply_configuration,
            self._settings_applied,
        )

    def _settings_applied(self, configuration: Dict[str, Any]) -> None:
        self.configuration = copy.deepcopy(configuration)
        if self.worker is None or not self.worker.is_alive():
            mode = str(
                configuration["application"].get(
                    "default_data_mode",
                    DATA_MODE_GENERATE,
                )
            )
            if mode in DATA_MODE_LABELS:
                self.data_mode_var.set(DATA_MODE_LABELS[mode])
                self._refresh_task_plugins()
        self._append_log(
            "Settings applied. Training parameters take effect at the "
            "next controller start."
        )

    def _apply_configuration(self, configuration: Dict[str, Any]) -> None:
        self.configuration = copy.deepcopy(configuration)
        training = self.configuration["training"]
        self.autonomous_var.set(bool(self.configuration["adaptive"]["enabled"]))
        self.auto_batch_var.set(bool(self.configuration["hardware"]
            ["auto_batch"].get("enabled", True)))
        self.manual_lr_var.set(str(training["learning_rate"]))
        self.manual_wd_var.set(str(training["weight_decay"]))
        self.manual_batch_var.set(str(
            self.configuration["hardware"]["batch_per_gpu"]
        ))
        self._refresh_manual_visibility()
        self.style = apply_ttk_theme(self.root, self.configuration)
        self.progress.apply_theme(self.configuration)
        self.loss_graph.apply_theme(self.configuration)
        self.network_parameter_graph.apply_theme(self.configuration)
        self.hardware_parameter_graph.apply_theme(self.configuration)
        self.autonomous_parameter_graph.apply_theme(self.configuration)
        self.header_frame.configure(
            height=int(self.configuration["gui"].get("header_height", 66))
        )
        self.header_icon.apply_theme(self.configuration)
        if hasattr(self, "right_dashboard"):
            self.right_dashboard.rowconfigure(
                1,
                minsize=int(
                    self.configuration["gui"].get(
                        "validation_graph_min_height",
                        210,
                    )
                ),
            )
            self.right_dashboard.rowconfigure(
                2,
                minsize=int(
                    self.configuration["gui"].get(
                        "hyperparameter_graph_min_height",
                        180,
                    )
                ),
            )
        if bool(self.configuration["gui"].get("show_header_icon", True)):
            self.header_icon.grid()
        else:
            self.header_icon.grid_remove()
        for graph in self.metric_graphs.values():
            graph.apply_theme(self.configuration)
        self._apply_native_colors()

    def _apply_native_colors(self) -> None:
        colors = self.configuration["colors"]
        self.root.configure(background=colors["background"])
        self.preview_label.configure(
            background=colors["graph_background"],
            foreground=colors["muted"],
            highlightthickness=0,
        )
        self.log_widget.configure(
            background=colors["log_background"],
            foreground=colors["text"],
            insertbackground=colors["text"],
            highlightthickness=0,
            font=(str(self.configuration["gui"]["mono_font"]), 8),
        )

    def open_help(self) -> None:
        path = os.path.join(documentation_root(), "index.html")
        try:
            webbrowser.open(Path(path).resolve().as_uri())
        except Exception as exc:
            self.messagebox.showerror("Help", str(exc))

    def _gpu_selection_changed(self) -> None:
        selected = sorted(
            gpu_id
            for gpu_id, variable in self.gpu_vars.items()
            if bool(variable.get())
        )
        with self.gpu_selection_lock:
            self.selected_gpu_ids = selected
        with self.process_lock:
            control_queue = self.active_control_queue
        if control_queue is not None:
            try:
                control_queue.put({"gpu_ids": selected})
            except Exception:
                pass
        target = selected if selected else "CPU"
        self._append_log(
            f"GPU selection: {target}. The change takes effect at the "
            "next safe process boundary."
        )

    def get_selected_gpu_ids(self) -> List[int]:
        with self.gpu_selection_lock:
            return list(self.selected_gpu_ids)

    def _set_controls_running(self, running: bool) -> None:
        state = "disabled" if running else "normal"
        self.start_button.configure(state="disabled" if running else "normal")
        self.stop_button.configure(state="normal" if running else "disabled")
        for widget in self.control_widgets:
            try:
                widget.configure(state=state)
            except Exception:
                pass
        for widget in (
            *self.network_checkbuttons,
            *self.loss_checkbuttons,
        ):
            try:
                widget.configure(state=state)
            except Exception:
                pass
        if not running:
            self.task_combo.configure(state="readonly")
            self.data_mode_combo.configure(state="readonly")
            self._refresh_task_plugins()

    def _manual_control_values(self) -> Dict[str, Any]:
        from air_core.training_controls import validate_controls

        return validate_controls({
            "autonomous": bool(self.autonomous_var.get()),
            "auto_batch_enabled": bool(self.auto_batch_var.get()),
            "learning_rate": self.manual_lr_var.get(),
            "weight_decay": self.manual_wd_var.get(),
            "batch_per_gpu": self.manual_batch_var.get(),
        })

    def _refresh_manual_visibility(self) -> None:
        if bool(self.autonomous_var.get()):
            self.manual_controls.pack_forget()
        else:
            self.manual_controls.pack(fill="x", pady=(4, 0))

    def _auto_batch_changed(self) -> None:
        enabled = bool(self.auto_batch_var.get())
        self.configuration["hardware"]["auto_batch"][
            "enabled"
        ] = enabled
        self._publish_training_controls()
        self._append_log(
            "Automatic runtime batch sizing "
            + ("enabled." if enabled else "disabled; current batch "
               "is retained.")
            + " A fresh isolated GPU safety calibration still runs "
            "at training start or resume."
        )
        try:
            save_json_atomic(self.parameter_path, self.configuration)
        except OSError as exc:
            self._append_log(f"Could not save batch setting: {exc}")

    def _training_mode_changed(self) -> None:
        self._refresh_manual_visibility()
        self._publish_training_controls()

    def _manual_control_entered(self, _event: Any = None) -> None:
        if not bool(self.autonomous_var.get()):
            self._publish_training_controls()

    def _publish_training_controls(self) -> None:
        from air_core.training_controls import (
            apply_control_configuration,
            write_controls,
        )

        try:
            controls = self._manual_control_values()
        except (ValueError, TypeError, OverflowError) as exc:
            self.status_var.set(f"Invalid training control: {exc}")
            return
        apply_control_configuration(self.configuration, controls)
        if self.runtime_control_path:
            write_controls(self.runtime_control_path, controls)
            self._append_log(
                "Training controls updated; new values are applied at "
                "the next safe epoch/round boundary."
            )
        else:
            self._append_log("Training strategy configured for next run.")

    def start(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        work_root = self.work_var.get().strip()
        if not work_root:
            self.messagebox.showerror("Output", "The output directory is missing.")
            return
        os.makedirs(work_root, exist_ok=True)
        task = self._selected_task()
        data_mode = self._selected_data_mode()
        networks = self._selected_networks()
        losses = self._selected_losses()
        if not networks:
            self.messagebox.showerror(
                "CNN selection",
                "Select at least one CNN.",
            )
            return
        if not losses:
            self.messagebox.showerror(
                "Loss selection",
                "Select at least one task-compatible loss function.",
            )
            return
        generator = self._generator_by_label(self.generator_var.get())
        if data_mode in GENERATION_DATA_MODES and generator is None:
            self.messagebox.showerror(
                "Generator",
                "No compatible generator is selected.",
            )
            return
        dataset_root = self.dataset_var.get().strip()
        real_data_root = self.real_var.get().strip()
        if real_data_root and not os.path.isdir(real_data_root):
            self.messagebox.showerror(
                "Real data",
                "The selected real-data directory does not exist.",
            )
            return
        sources: List[Dict[str, Any]] = []
        self.dataset_open_paths = []
        if data_mode in EXISTING_DATA_MODES:
            if not dataset_root or not os.path.isdir(dataset_root):
                self.messagebox.showerror(
                    "Training data",
                    "Select a valid training-dataset directory.",
                )
                return
            existing_paths = build_dataset_paths(dataset_root)
            sources.append({"label": "existing", "paths": existing_paths})
            self.dataset_open_paths.append(os.path.abspath(dataset_root))
        output_paths = build_output_paths(work_root, task)
        if data_mode in GENERATION_DATA_MODES:
            generated_paths = build_dataset_paths(output_paths["dataset"])
            sources.append({"label": "generated", "paths": generated_paths})
            self.dataset_open_paths.append(output_paths["dataset"])
        count = len(scan_training_sources(sources))
        minimum = int(
            self.configuration["application"]["minimum_training_images"]
        )
        if data_mode == DATA_MODE_EXISTING and count < minimum:
            self.messagebox.showerror(
                "Training data",
                f"Only {count} complete IMAGE/GT pairs were found.",
            )
            return
        self.training_csv_path = os.path.join(
            output_paths["logs"],
            "training_overview.csv",
        )
        from air_core.training_controls import (
            apply_control_configuration,
            control_path,
            write_controls,
        )

        try:
            live_controls = self._manual_control_values()
        except (ValueError, TypeError, OverflowError) as exc:
            self.messagebox.showerror("Training controls", str(exc))
            return
        apply_control_configuration(self.configuration, live_controls)
        self.runtime_control_path = control_path(output_paths)
        write_controls(self.runtime_control_path, live_controls)
        self._append_log(
            "Start/resume: GPU batch safety calibration is scheduled "
            "for each selected CNN/loss candidate. Runtime auto-batch "
            f"{'ON' if live_controls['auto_batch_enabled'] else 'OFF'} "
            "(OFF retains the calibrated/last batch)."
        )
        options = {
            "task": task,
            "data_mode": data_mode,
            "work_root": work_root,
            "existing_dataset_root": dataset_root,
            "real_data_root": real_data_root,
            "generator": generator.to_dict() if generator else None,
            "losses": [record.to_dict() for record in losses],
            "networks": [record.to_dict() for record in networks],
            "configuration": copy.deepcopy(self.configuration),
        }
        self.stop_event.clear()
        self.status_var.set("Running")
        self.cycle_var.set("–")
        self.phase_var.set("Initialization")
        self.current_model_var.set("–")
        self.best_model_var.set("–")
        self.run_started_at = time.time()
        self.run_started_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._update_runtime_display()
        self.dataset_count_var.set(str(count))
        self.progress.start()
        self._set_controls_running(True)
        self.worker = threading.Thread(
            target=self._controller_worker,
            args=(options,),
            name="gui-controller-supervisor",
            daemon=True,
        )
        self.worker.start()

    def _controller_worker(self, options: Dict[str, Any]) -> None:
        context = mp.get_context("spawn")
        try:
            while not self.stop_event.is_set():
                gpu_ids = self.get_selected_gpu_ids()
                process_stop_event = context.Event()
                process_messages = context.Queue()
                control_queue = context.Queue()
                process_options = copy.deepcopy(options)
                process_options["configuration"] = copy.deepcopy(
                    self.configuration
                )
                process = context.Process(
                    target=training_controller_process_entry,
                    args=(
                        self.parameter_path,
                        process_options,
                        gpu_ids,
                        process_stop_event,
                        process_messages,
                        control_queue,
                    ),
                    name="restoration-controller",
                )
                with self.process_lock:
                    self.active_process = process
                    self.active_process_stop_event = process_stop_event
                    self.active_control_queue = control_queue
                process.start()
                reason = "stopped"
                last_gpu_ids = list(gpu_ids)
                while process.is_alive():
                    reason = self._relay_controller_messages(
                        process_messages,
                        reason,
                    )
                    if self.stop_event.is_set():
                        process_stop_event.set()
                    current_gpu_ids = self.get_selected_gpu_ids()
                    if current_gpu_ids != last_gpu_ids:
                        try:
                            control_queue.put({"gpu_ids": current_gpu_ids})
                            last_gpu_ids = current_gpu_ids
                        except Exception:
                            pass
                    time.sleep(0.10)
                process.join(timeout=5.0)
                reason = self._relay_controller_messages(
                    process_messages,
                    reason,
                )
                exit_code = process.exitcode
                with self.process_lock:
                    self.active_process = None
                    self.active_process_stop_event = None
                    self.active_control_queue = None
                try:
                    process_messages.cancel_join_thread()
                    process_messages.close()
                except Exception:
                    pass
                try:
                    control_queue.cancel_join_thread()
                    control_queue.close()
                except Exception:
                    pass
                try:
                    process.close()
                except Exception:
                    pass
                if self.stop_event.is_set():
                    break
                if reason == "gpu_restart":
                    self.messages.put(
                        (
                            "log",
                            "The previous controller/CUDA process ended; "
                            "restarting with the new GPU selection.",
                        )
                    )
                    continue
                if reason == "error" or exit_code not in (0, None):
                    if reason != "error":
                        self.messages.put(
                            (
                                "error",
                                f"Controller exited with code {exit_code}.",
                            )
                        )
                    break
                break
        except Exception:
            self.messages.put(("error", traceback.format_exc()))
        finally:
            with self.process_lock:
                process = self.active_process
                process_stop_event = self.active_process_stop_event
            if process_stop_event is not None:
                process_stop_event.set()
            if process is not None and process.is_alive():
                process.join(timeout=12.0)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5.0)
            with self.process_lock:
                self.active_process = None
                self.active_process_stop_event = None
                self.active_control_queue = None
            self.runtime_control_path = ""
            self.messages.put(("done", None))

    def _relay_controller_messages(self, source: Any, reason: str) -> str:
        while True:
            try:
                message_type, payload = source.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break
            if message_type == "process_exit":
                if isinstance(payload, dict):
                    reason = str(payload.get("reason", reason))
                continue
            self.messages.put((message_type, payload))
        return reason

    def cancel(self) -> None:
        self.stop_event.set()
        with self.process_lock:
            process_stop_event = self.active_process_stop_event
        if process_stop_event is not None:
            process_stop_event.set()
        self.status_var.set("Preparing stop")
        self.phase_var.set("Stop requested")
        self.stop_button.configure(state="disabled")
        self._append_log(
            "Controlled stop requested. CUDA child processes will terminate "
            "and release their contexts completely."
        )

    def _update_runtime_display(self) -> None:
        """Show start timestamp and elapsed wall time in one compact cell."""
        if self.run_started_at is None:
            self.start_time_var.set(self.run_started_text)
            return
        elapsed = max(0, int(time.time() - self.run_started_at))
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        self.start_time_var.set(
            f"{self.run_started_text} · {hours:02d}:{minutes:02d}:{seconds:02d}"
        )
        if not self.closing:
            self.runtime_job = self.root.after(
                1000,
                self._update_runtime_display,
            )

    def _stop_runtime_clock(self) -> None:
        if self.runtime_job is not None:
            try:
                self.root.after_cancel(self.runtime_job)
            except self.tk.TclError:
                pass
        self.runtime_job = None
        if self.run_started_at is not None:
            elapsed = max(0, int(time.time() - self.run_started_at))
            hours, remainder = divmod(elapsed, 3600)
            minutes, seconds = divmod(remainder, 60)
            self.start_time_var.set(
                f"{self.run_started_text} · {hours:02d}:{minutes:02d}:{seconds:02d}"
            )
        self.run_started_at = None

    @staticmethod
    def _open_path(path: str) -> None:
        """Open a file or directory with the platform default application."""
        absolute = os.path.abspath(path)
        if os.name == "nt":
            os.startfile(absolute)  # type: ignore[attr-defined]
            return
        command = ["open", absolute] if sys.platform == "darwin" else [
            "xdg-open",
            absolute,
        ]
        subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def open_dataset_folders(self, _event: Any = None) -> None:
        paths = [path for path in self.dataset_open_paths if os.path.isdir(path)]
        if not paths:
            selected = self.dataset_var.get().strip()
            if selected and os.path.isdir(selected):
                paths = [selected]
        if not paths:
            self.messagebox.showinfo(
                "Datasets",
                "No dataset directory is available yet.",
            )
            return
        try:
            for path in paths:
                self._open_path(path)
        except Exception as exc:
            self.messagebox.showerror("Open datasets", str(exc))

    def open_preview(self, _event: Any = None) -> None:
        if not self.preview_path or not os.path.isfile(self.preview_path):
            return
        try:
            self._open_path(self.preview_path)
        except Exception as exc:
            self.messagebox.showerror("Open preview", str(exc))

    def open_training_csv_readonly(self, _event: Any = None) -> None:
        source = self.training_csv_path
        if not source or not os.path.isfile(source):
            self.messagebox.showinfo(
                "Validation Loss",
                "The CSV overview is created after the first completed "
                "training epoch.",
            )
            return
        try:
            cache_dir = os.path.join(
                os.path.dirname(source),
                ".readonly",
            )
            os.makedirs(cache_dir, exist_ok=True)
            snapshot = os.path.join(cache_dir, "training_overview_readonly.csv")
            shutil.copy2(source, snapshot)
            try:
                os.chmod(snapshot, stat.S_IREAD)
            except OSError:
                pass
            self._open_path(snapshot)
        except Exception as exc:
            self.messagebox.showerror("Open CSV", str(exc))

    def _start_system_monitor(self) -> None:
        self.monitor_worker = threading.Thread(
            target=self._monitor_loop,
            name="system-monitor",
            daemon=True,
        )
        self.monitor_worker.start()

    def _monitor_loop(self) -> None:
        while not self.monitor_stop_event.is_set():
            # Monitoring is independent of the training-device selection.
            metrics = collect_system_metrics()
            self.messages.put(("metrics", metrics))
            interval = max(
                0.25,
                float(self.configuration["gui"]["metric_interval_seconds"]),
            )
            self.monitor_stop_event.wait(interval)

    def _append_log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_widget.configure(state="normal")
        self.log_widget.insert("end", f"[{stamp}] {message}\n")
        self.log_widget.see("end")
        self.log_widget.configure(state="disabled")

    def _update_info(self, values: Dict[str, Any]) -> None:
        if "cycle" in values:
            cycle = values["cycle"]
            self.cycle_var.set(
                f"Round {cycle}" if str(cycle) != "–" else "–"
            )
        if "training" in values:
            self.phase_var.set(str(values["training"]))
        if "start_time" in values and self.run_started_at is None:
            self.run_started_text = str(values["start_time"])
            self._update_runtime_display()
        if "dataset_count" in values:
            self.dataset_count_var.set(str(values["dataset_count"]))
        if "current_model" in values:
            model = str(values["current_model"])
            epoch = values.get("current_epoch")
            if epoch is not None and model not in {"", "–"}:
                model = f"{model} (epoch {int(epoch)})"
            self.current_model_var.set(model)

    def _update_model_rows(self, rows: Sequence[Dict[str, Any]]) -> None:
        for item in self.model_tree.get_children():
            self.model_tree.delete(item)
        best = "–"
        for row in rows:
            network_name = str(
                row.get("display_name") or row.get("network", "–")
            )
            loss_name = str(
                row.get("loss_display_name") or row.get("loss", "–")
            )
            if best == "–":
                best_epoch = int(row.get("epoch", 0) or 0)
                best = (
                    f"{network_name} · {loss_name} "
                    f"(epoch {best_epoch})"
                )
            self.model_tree.insert(
                "",
                "end",
                values=(
                    row.get("rank", "–"),
                    network_name,
                    loss_name,
                    row.get("epoch", 0),
                    self._format_number(row.get("validation_loss"), 5),
                    self._format_number(row.get("psnr"), 2),
                    self._format_number(row.get("ssim"), 4),
                    row.get("samples_seen_total", "–"),
                    row.get("batch_per_gpu", "–"),
                ),
            )
        self.best_model_var.set(best)

    @staticmethod
    def _format_number(value: Any, digits: int) -> str:
        try:
            number = float(value)
            return f"{number:.{digits}f}" if np.isfinite(number) else "–"
        except Exception:
            return "–"

    def _update_metrics(self, metrics: Dict[str, Any]) -> None:
        for key in ("gpu", "vram"):
            values = metrics.get(key, {})
            if not isinstance(values, dict):
                values = {}
            self.metric_graphs[key].add_values(values)
        for key in ("cpu", "ram"):
            self.metric_graphs[key].add_value(metrics.get(key))

    def _set_preview(self, path: str) -> None:
        if not path or not os.path.isfile(path):
            return
        self.preview_path = path
        self.preview_name_var.set(os.path.basename(path))
        self._render_preview()

    def _schedule_preview_resize(self, _event: Any = None) -> None:
        if not self.preview_path:
            return
        if self.preview_resize_job is not None:
            try:
                self.root.after_cancel(self.preview_resize_job)
            except self.tk.TclError:
                pass
        self.preview_resize_job = self.root.after(150, self._render_preview)

    def _render_preview(self) -> None:
        self.preview_resize_job = None
        if not self.preview_path:
            return
        try:
            with Image.open(self.preview_path) as image:
                preview = image.convert("RGB")
                width = max(500, self.preview_label.winfo_width() - 12)
                height = max(
                    180,
                    min(
                        int(self.configuration["preview"]["maximum_height"]),
                        self.preview_label.winfo_height() - 12,
                    ),
                )
                resampling = getattr(Image, "Resampling", Image)
                preview.thumbnail((width, height), resampling.LANCZOS)
                self.preview_photo = self.ImageTk.PhotoImage(preview)
            self.preview_label.configure(image=self.preview_photo, text="")
        except Exception as exc:
            self._append_log(f"Preview could not be displayed: {exc}")

    def _poll_messages(self) -> None:
        try:
            while True:
                message_type, payload = self.messages.get_nowait()
                if message_type == "log":
                    self._append_log(str(payload))
                elif message_type == "status":
                    self.status_var.set(str(payload))
                elif message_type == "info" and isinstance(payload, dict):
                    self._update_info(payload)
                elif message_type == "preview":
                    self._set_preview(str(payload))
                elif message_type == "metrics" and isinstance(payload, dict):
                    self._update_metrics(payload)
                elif message_type == "model_update" and isinstance(
                    payload, dict
                ):
                    self.loss_graph.update_network(payload)
                    self.network_parameter_graph.update_candidate(payload)
                    self.hardware_parameter_graph.update_candidate(payload)
                    epoch_range = self.loss_graph.epoch_range
                    self.network_parameter_graph.set_epoch_range(epoch_range)
                    self.hardware_parameter_graph.set_epoch_range(epoch_range)
                    self.autonomous_parameter_graph.set_epoch_range(
                        epoch_range
                    )
                elif message_type == "strategy_update" and isinstance(
                    payload, dict
                ):
                    self.autonomous_parameter_graph.update_history(
                        payload.get("history", [])
                    )
                    self.autonomous_parameter_graph.set_epoch_range(
                        self.loss_graph.epoch_range
                    )
                elif message_type == "model_rows":
                    self._update_model_rows(payload)
                elif message_type == "error":
                    self.status_var.set("Error")
                    self.phase_var.set("Error")
                    self._append_log(f"\nERROR:\n{payload}")
                    self.messagebox.showerror(
                        "Training failed",
                        "Details are available in the live log.",
                    )
                elif message_type == "done":
                    self.progress.stop()
                    self._stop_runtime_clock()
                    self._set_controls_running(False)
                    if self.status_var.get() != "Error":
                        self.status_var.set("Finished")
        except queue.Empty:
            pass
        if not self.closing:
            self.poll_job = self.root.after(100, self._poll_messages)

    def close(self) -> None:
        self.closing = True
        self.monitor_stop_event.set()
        self._stop_runtime_clock()
        try:
            self.root.after_cancel(self.poll_job)
        except self.tk.TclError:
            pass
        if self.worker is not None and self.worker.is_alive():
            self.cancel()
            self.root.after(200, self._finish_close)
            return
        self.root.destroy()

    def _finish_close(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.root.after(200, self._finish_close)
            return
        self.root.destroy()


def launch_gui() -> None:
    """Start the GUI without importing or initializing CUDA."""
    import tkinter as tk

    root = tk.Tk()
    TrainingApp(root)
    root.mainloop()
