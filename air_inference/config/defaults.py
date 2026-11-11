"""Default configuration for AIR Inference Studio & Batch Processor."""

from __future__ import annotations

from typing import Any, Dict

<<<<<<< HEAD
=======
from air_core.gui.appearance import apply_appearance, DARK_COLORS, BRIGHT_COLORS

>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
from air_inference.version import APP_VERSION


def default_configuration() -> Dict[str, Any]:
    """Return a complete JSON-serializable inference configuration."""
<<<<<<< HEAD
    return {
=======
    configuration = {
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        "application": {
            "version": APP_VERSION,
            "recursive": True,
            "resume": True,
            "skip_existing": True,
            "create_confidence_maps": True,
            "create_preview_png": True,
            "create_summary_graphs": True,
            "maximum_retries": 3,
        },
        "paths": {
            "input_folder": "",
            "output_folder": "",
            "model_root": "",
            "checkpoint": "",
            "trainer_parameter_file": "config/trainer_parameters.json",
        },
        "model_selection": {
            "selection_profile": "general",
            "prefer_best_model": True,
            "task_filter": "all",
            "network_compatibility": "architecture",
        },
        "hardware": {
            "device_mode": "auto",
            "gpu_ids": None,
            "use_amp": True,
            "allow_tf32": True,
            "batch_per_gpu": 2,
            "cpu_batch_size": 1,
            "auto_batch": {
                "enabled": True,
                "minimum_per_gpu": 1,
                "maximum_per_gpu": 32,
                "growth_factor": 2,
                "safety_factor": 0.80,
                "probe_timeout_seconds": 120,
                "reuse_cache": True,
                "retry_oom": True,
                "retry_cuda_error": True,
            },
        },
        "inference": {
            "tile_size": 512,
            "overlap": 96,
            "blend_mode": "hann",
            "normalization_source": "checkpoint",
            "normalization": "percentile",
            "percentile_low": 0.5,
            "percentile_high": 99.5,
            "reinterpret_signed_8bit_as_uint8": True,
            "confidence_error_percentile": 99.0,
            "minimum_tile_multiple": 32,
        },
        "provenance": {
            "create_run_manifest": True,
            "manifest_filename": "run_manifest.json",
            "hash_input_files": True,
            "hash_output_files": True,
        },
        "output": {
            "default_parent_name": "AIR_results",
            "denoising_prefix": "denoise_",
            "motion_prefix": "motion_",
            "ring_prefix": "ring_",
            "generic_prefix": "restore_",
            "preserve_relative_structure": True,
            "preserve_tiff_resolution": True,
            "confidence_dtype": "uint16",
            "csv_filename": "inference_log.csv",
            "summary_png_filename": "inference_summary.png",
            "ranking_png_filename": "model_ranking.png",
        },
        "preview": {
            "automatic_first_image": True,
            "maximum_display_size": 1400,
            "heatmap_colormap": "jet",
            "heatmap_alpha": 0.42,
            "title_font_size": 18,
            "cache_directory": "",
        },
        "gui": {
            "window_width": 1580,
            "window_height": 960,
            "minimum_width": 1180,
            "minimum_height": 760,
            "font": "Segoe UI",
            "mono_font": "Consolas",
            "metric_interval_seconds": 1.5,
            "metric_history": 120,
            "progress_height": 10,
            "progress_interval_ms": 18,
            "progress_scanner_fraction": 0.10,
            "progress_glow_segments": 11,
            "header_height": 66,
            "header_icon_size": 54,
            "thumbnail_size": 86,
            "preview_zoom_step": 1.20,
        },
<<<<<<< HEAD
=======
        "appearance": {
            "mode": "system",
            "dark_colors": dict(DARK_COLORS),
            "bright_colors": dict(BRIGHT_COLORS),
        },
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        "colors": {
            "background": "#0b111a",
            "panel": "#121b28",
            "panel_alt": "#172334",
            "input": "#0f1722",
            "text": "#e8eef7",
            "muted": "#8fa0b5",
            "border": "#26374d",
            "moonlight": "#0b4070",
            "moonlight_active": "#9bc7ec",
            "accent": "#3b82f6",
            "success": "#22c55e",
            "warning": "#f59e0b",
            "danger": "#ef4444",
            "log_background": "#09101a",
            "graph_background": "#0c1521",
            "gpu_curve": "#38bdf8",
            "vram_curve": "#a78bfa",
            "cpu_curve": "#34d399",
            "ram_curve": "#fbbf24",
            "progress_scanner": "#c4361d",
            "progress_core": "#fa5b3e",
        },
    }
<<<<<<< HEAD
=======
    return apply_appearance(configuration)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
