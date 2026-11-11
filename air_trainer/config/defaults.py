<<<<<<< HEAD
"""Default configuration for AIR Suite v1.3.1."""
=======
"""Default configuration for AIR Suite v2.0.1."""
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)

from __future__ import annotations

from typing import Any, Dict

<<<<<<< HEAD
=======
from air_core.gui.appearance import apply_appearance, DARK_COLORS, BRIGHT_COLORS

>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
from air_trainer.version import APP_VERSION


def default_configuration() -> Dict[str, Any]:
    """Return a complete, JSON-serializable configuration."""
<<<<<<< HEAD
    return {
=======
    configuration = {
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        "application": {
            "version": APP_VERSION,
            "continuous_training": True,
            "max_training_rounds": 0,
            "seed": 42,
            "minimum_training_images": 2,
            "checkpoint_every_epoch": True,
            "headless_preview": False,
            "default_data_mode": "generate",
        },
        "hardware": {
            "device_mode": "auto",
            "use_amp": True,
            "allow_tf32": True,
            "batch_per_gpu": 4,
            "num_workers": 8,
            "num_workers_windows": 4,
            "persistent_workers": True,
            "prefetch_factor": 4,
            "pin_memory": True,
            "gradient_clip": 1.0,
            "auto_batch": {
                "enabled": True,
                "minimum_per_gpu": 1,
                "maximum_per_gpu": 64,
                "growth_factor": 2,
                "safety_factor": 0.80,
                "probe_timeout_seconds": 150,
                "reuse_cache": True,
                "retry_training_oom": True,
                "retry_cuda_error": True,
                "maximum_training_retries": 3,
            },
        },
        "training": {
            "base_channels": 32,
            "learning_rate": 0.0002,
            "weight_decay": 0.000001,
            "validation_fraction": 0.10,
            "patch_size": 512,
            "augmentation": True,
            "augmentation_strength": 1.0,
            "epochs_per_round": 2,
            "new_series_per_round": 2,
            "train_immediately_on_resume": True,
            "scheduler_patience": 3,
            "scheduler_factor": 0.5,
            "mask_derive_threshold": 0.025,
            "normalization": "dtype",
            "percentile_low": 0.5,
            "percentile_high": 99.5,
            "reinterpret_signed_8bit_as_uint8": True,
        },
        "adaptive": {
            "enabled": True,
            "dynamic_schedule": {
                "enabled": True,
                "dataset_bands": [
                    {
                        "maximum_images": 1999,
                        "epochs": 5,
                        "new_series": 40,
                    },
                    {
                        "maximum_images": 9999,
                        "epochs": 3,
                        "new_series": 24,
                    },
                    {
                        "maximum_images": 49999,
                        "epochs": 2,
                        "new_series": 14,
                    },
                    {
                        "maximum_images": None,
                        "epochs": 1,
                        "new_series": 8,
                    },
                ],
                "plateau_rounds": 2,
                "plateau_relative_improvement": 0.002,
                "strong_relative_improvement": 0.02,
                "regression_relative_threshold": 0.02,
                "plateau_series_multiplier": 1.50,
                "strong_series_multiplier": 0.75,
                "minimum_new_series": 1,
                "maximum_new_series": 100,
                "minimum_epochs": 1,
                "maximum_epochs": 6,
            },
            "dynamic_batch": {
                "enabled": True,
                "target_vram_low_percent": 62.0,
                "target_vram_high_percent": 90.0,
                "required_measurements": 3,
                "measurement_window": 4,
                "increase_percent_per_epoch": 10.0,
                "decrease_percent_per_epoch": 10.0,
                "minimum_per_gpu": 1,
                "maximum_per_gpu": 128,
            },
            "training_budget": {
                "mode": "equal_samples",
                "samples_per_candidate": 0,
                "dataset_multiplier": 1.0,
                "minimum_samples_per_candidate": 0,
                "maximum_samples_per_candidate": 0,
            },
            "patch_curriculum": {
                "enabled": True,
                "sizes": [128, 256, 384, 512],
                "minimum_images_per_stage": [0, 1500, 7000, 20000],
                "regress_on_validation_drop": True,
            },
            "network_scaling": {
                "mode": "auto_vram",
                "lock_after_first_selection": True,
                "profiles": [
                    {"minimum_vram_gb": 0.0, "base_channels": 12},
                    {"minimum_vram_gb": 8.0, "base_channels": 16},
                    {"minimum_vram_gb": 16.0, "base_channels": 24},
                    {"minimum_vram_gb": 24.0, "base_channels": 32},
                    {"minimum_vram_gb": 40.0, "base_channels": 48},
                ],
            },
            "network_tournament": {
                "mode": "all",
                "warmup_rounds": 2,
                "top_k": 3,
                "minimum_networks": 1,
                "exploration_interval": 5,
            },
            "difficulty": {
                "enabled": True,
                "initial": 0.35,
                "minimum": 0.05,
                "maximum": 1.0,
                "increase_on_plateau": 0.08,
                "decrease_on_regression": 0.10,
                "increase_on_success": 0.02,
            },
            "replay": {
                "enabled": True,
                "maximum_generated_images": 50000,
                "prune_generated_dataset": True,
                "ema_alpha": 0.35,
                "hard_weight": 3.0,
                "medium_weight": 1.6,
                "easy_weight": 0.8,
                "recent_weight": 2.0,
                "recent_rounds": 2,
                "samples_per_epoch": 0,
                "hard_sample_report_count": 32,
            },
            "hyperparameters": {
                "mode": "evolutionary",
                "interval_rounds": 1,
                "mutation_scale": 0.18,
                "acceptance_margin": 0.0005,
                "population_exploit_fraction": 0.25,
                "copy_best_hparams_to_worst": True,
                "ranges": {
                    "learning_rate": [0.00001, 0.002],
                    "weight_decay": [0.0, 0.002],
                    "mask_loss_scale": [0.40, 2.50],
                    "image_loss_scale": [0.50, 2.50],
                    "detail_loss_scale": [0.50, 3.00],
                    "augmentation_strength": [0.0, 1.0],
                },
            },
        },
        "loss": {
            "default_by_task": {
                "denoising": "denoising_detail_preserving",
                "motion_artifact": "motion_composite",
                "ring_artifact": "ring_composite",
            },
            "parameters": {},
        },
        "metrics": {
            "ssim_window": 11,
            "data_range": 1.0,
        },
        "performance": {
            "enabled": True,
            "resource_sample_interval_seconds": 0.75,
            "cuda_timing_sample_every_batches": 10,
            "log_detailed_epoch_metrics": True,
        },
        "preview": {
            "save_validation_preview": True,
            "maximum_height": 560,
            "panel_width": 480,
            "title_font_size": 24,
            "heatmap_alpha": 0.42,
            "heatmap_colormap": "jet",
            "real_normalization": "percentile",
            "real_percentile_low": 0.5,
            "real_percentile_high": 99.5,
            "real_tile_size": 512,
            "real_overlap": 96,
            "real_recursive": True,
            "confidence_error_percentile": 99.0,
        },
        "generator": {
            "num_workers_gen": 4,
            "queue_size": 8,
            "wait_seconds": 0.25,
            "join_timeout_seconds": 12.0,
            "parameters": {},
        },
        "gui": {
            "window_width": 1560,
            "window_height": 940,
            "minimum_width": 1180,
            "minimum_height": 760,
            "font": "Segoe UI",
            "mono_font": "Consolas",
            "metric_interval_seconds": 1.5,
            "metric_history": 120,
            "system_row_height": 112,
            "loss_log_scale": False,
<<<<<<< HEAD
            "progress_height": 10,
=======
            "progress_height": 6,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            "progress_interval_ms": 18,
            "progress_scanner_fraction": 0.10,
            "progress_glow_segments": 11,
            "remember_window_geometry": True,
            "show_header_icon": True,
            "header_height": 66,
            "header_icon_size": 54,
            "validation_graph_min_height": 210,
            "hyperparameter_graph_min_height": 180,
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
            "hyperparameter_curve": "#60a5fa",
        },
    }
<<<<<<< HEAD
=======
    return apply_appearance(configuration)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
