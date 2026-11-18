"""Regression checks for AIR Suite v2.0.3 GUI and monitoring changes."""

from __future__ import annotations

import copy
import math
import os
import tempfile
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from air_core import system_metrics
from air_trainer.config.defaults import default_configuration
from air_trainer.gui.settings import SettingsDialog, SIMPLE_PARAMETER_PATHS


def test_all_gpu_monitoring() -> None:
    original = system_metrics._run_nvidia_smi

    def fake(arguments, timeout=3.0):
        if arguments and arguments[0].startswith("--query-gpu=index,utilization"):
            return "0, 17, 120, 1000\n1, 66, 500, 1000\n2, 0, 0, 2000\n"
        return ""

    try:
        system_metrics._run_nvidia_smi = fake
        all_gpus = system_metrics.collect_system_metrics()
        assert list(all_gpus["gpu"].values()) == [17, 66, 0]
        assert all_gpus["vram"]["1"] == 50.0
        selected = system_metrics.collect_system_metrics([1])
        assert selected["gpu"] == {"1": 66.0}
        none_selected = system_metrics.collect_system_metrics([])
        assert none_selected["gpu"] == {}
    finally:
        system_metrics._run_nvidia_smi = original


def test_plugin_hot_reload() -> None:
    """Check that a plugin edit takes effect even with unchanged mtime/size."""
    from air_core.plugin_registry import (
        discover_all_plugins, import_plugin_module,
    )
    with tempfile.TemporaryDirectory() as directory:
        plugin = Path(directory) / "net_hello.py"
        header = (
            "PLUGIN_INFO = {'name': 'hello', 'tasks': ['denoising']}\n"
        )
        plugin.write_text(header + "TOKEN = 'one'\n", encoding="utf-8")
        networks = discover_all_plugins([directory])[1]
        assert len(networks) == 1
        assert import_plugin_module(str(plugin)).TOKEN == "one"
        timestamp = plugin.stat().st_mtime_ns
        plugin.write_text(header + "TOKEN = 'two'\n", encoding="utf-8")
        os.utime(plugin, ns=(timestamp, timestamp))
        assert import_plugin_module(str(plugin)).TOKEN == "two"
        assert discover_all_plugins([directory])[1][0].file_hash != (
            networks[0].file_hash
        )


def test_graph_series_and_gui() -> None:
    import tkinter as tk
    from tkinter import ttk
    from air_core.gui.graphs import (
        MetricGraph, MultiMetricGraph, LossGraph,
        AutonomousParameterGraph, NetworkTrainingParameterGraph,
        HardwareParameterGraph,
    )
    from air_core.gui.graph_table import show_graph_table
    from air_core.gui.style import apply_ttk_theme

    root = tk.Tk()
    root.withdraw()
    configuration = default_configuration()
    apply_ttk_theme(root, configuration)
    try:
        gpu = MultiMetricGraph(root, "GPU", "gpu_curve", configuration)
        gpu.add_values({"0": 12.5, "1": 75.0, "2": 0})
        gpu.add_values({"0": 19, "1": 72, "2": 0})
        gpu.add_values({"0": 33, "1": 71, "2": 4})
        columns, rows = gpu.table_data()
        assert columns == ["Sample", "GPU 0 (%)", "GPU 1 (%)", "GPU 2 (%)"]
        assert len(rows) == 3 and rows[-1] == [3, 33.0, 71.0, 4.0]
        gpu.add_values({"0": 10, "2": 6})
        assert math.isnan(gpu.table_data()[1][-1][2])
        # Historical GPU series must survive temporary telemetry gaps.
        assert "1" in gpu.values

        cpu = MetricGraph(root, "CPU", "cpu_curve", configuration)
        cpu.add_value(55.0)
        cpu.add_value(None)
        assert cpu.table_data()[1][0] == [1, 55.0]
        assert math.isnan(cpu.table_data()[1][1][1])

        loss = LossGraph(root, configuration)
        loss.update_network({"candidate_id": "unet/l1",
                             "history": {"train": [0.2, 0.1],
                                         "validation": [0.25, 0.15]}})
        cols, data = loss.table_data()
        assert len(cols) == 3 and data[1] == [2, 0.1, 0.15]

        autonomous = AutonomousParameterGraph(root, configuration)
        autonomous.update_history([{"epoch": 1, "patch_size": 256,
                                    "difficulty": 0.4, "networks": {}}])
        acols, arows = autonomous.table_data()
        assert "Patch" in acols and arows[0][acols.index("Patch")] == 256

        for cls in (NetworkTrainingParameterGraph, HardwareParameterGraph):
            graph = cls(root, configuration)
            graph.update_candidate({"candidate_id": "unit", "epoch": 1,
                                    "batch_per_gpu": 2,
                                    "hyperparameters": {"learning_rate": 1e-4}})
            gcols, grows = graph.table_data()
            assert grows and grows[0][0] == 1

        for graph in (gpu, cpu, loss, autonomous):
            assert graph.widget.bind("<Button-1>")
        # The viewer is a read-only Tk table, not a disk write.
        window = show_graph_table(root, "GPU", columns, rows)
        assert window.winfo_exists()
        tables = [child for child in window.winfo_children()]
        assert tables
        window.destroy()
    finally:
        root.update()
        root.destroy()


def test_trainer_gui_and_settings() -> None:
    import tkinter as tk
    import air_trainer.gui.app as app_module
    from air_core.gui.style import apply_ttk_theme

    original_descriptions = app_module.available_gpu_descriptions
    original_metrics = app_module.collect_system_metrics
    app_module.available_gpu_descriptions = lambda: []
    app_module.collect_system_metrics = lambda ids=None: {
        "gpu": {"0": 0, "1": 0}, "vram": {"0": 0, "1": 0},
        "cpu": 0, "ram": 0,
    }
    root = tk.Tk()
    root.withdraw()
    app = None
    try:
        app = app_module.TrainingApp(root)
        root.update_idletasks()
        assert app.help_button.master is app.header_frame
        assert app.settings_button.master is app.header_frame
        assert app.header_icon.label.winfo_manager() == "grid"
        assert app.help_button.grid_info()["column"] == 3
        assert app.settings_button.grid_info()["column"] == 4
        assert "gpu" in app.metric_graphs and "vram" in app.metric_graphs
        count = (len(app.generators), len(app.networks), len(app.losses))
        assert all(item > 0 for item in count)
        app.refresh_plugins()
        assert count == (len(app.generators), len(app.networks),
                         len(app.losses))
        with tempfile.TemporaryDirectory() as temporary:
            config = copy.deepcopy(app.configuration)
            parameter_path = str(Path(temporary) / "parameters.json")
            dialog = SettingsDialog(
                root, config, parameter_path, app.generators, app.losses,
                lambda updated: None, lambda updated: None,
            )
            full = sum(len(dialog._visible_paths(category))
                       for category in dialog.category_paths)
            assert dialog.full_parameters_var.get() is True
            dialog._toggle_parameter_mode()
            simple = sum(len(dialog._visible_paths(category))
                         for category in dialog.category_paths)
            assert 0 < simple < full
            assert ("training", "learning_rate") in SIMPLE_PARAMETER_PATHS
            assert all(dialog._visible_paths(category)
                       for category in dialog.category_list.get(0, "end"))
            dialog._toggle_parameter_mode()
            assert sum(len(dialog._visible_paths(category))
                       for category in dialog.category_paths) == full
            dialog.window.destroy()
    finally:
        if app is not None:
            app.closing = True
            app.monitor_stop_event.set()
        root.destroy()
        app_module.available_gpu_descriptions = original_descriptions
        app_module.collect_system_metrics = original_metrics


def main() -> None:
    test_all_gpu_monitoring()
    test_plugin_hot_reload()
    if os.name == "nt" or os.environ.get("DISPLAY"):
        test_graph_series_and_gui()
        test_trainer_gui_and_settings()
    print("AIR Suite v2.0.3 monitoring/graph/settings tests passed")


if __name__ == "__main__":
    main()
