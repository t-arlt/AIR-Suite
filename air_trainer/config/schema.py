"""Metadata used by the graphical parameter editor."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Tuple

PathTuple = Tuple[str, ...]

SECTION_LABELS = {
<<<<<<< HEAD
=======
    "appearance": "Colors",
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    "application": "Application",
    "hardware": "Hardware and CUDA",
    "training": "Training",
    "adaptive": "Autonomous training strategy",
    "loss": "Loss functions",
    "metrics": "Quality metrics",
    "performance": "Performance profiling",
    "preview": "Network output and preview",
    "generator": "Producer and generators",
    "gui": "User interface",
    "colors": "Colors",
}

FIELD_SCHEMA: Dict[PathTuple, Dict[str, Any]] = {
<<<<<<< HEAD
=======
    ("appearance", "mode"): {
        "label": "Appearance mode",
        "description": "System follows OS settings; Dark retains the old palette.",
        "choices": ["system", "dark", "bright"],
    },
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    ("application", "continuous_training"): {
        "label": "Continuous training",
        "description": "Automatically start another round after completion.",
    },
    ("application", "max_training_rounds"): {
        "label": "Maximum training rounds",
        "description": "Use 0 for unlimited autonomous training.",
        "minimum": 0,
    },
    ("application", "minimum_training_images"): {
        "label": "Minimum complete training images",
        "minimum": 2,
    },
    ("application", "checkpoint_every_epoch"): {
        "label": "Save a checkpoint after every epoch",
    },
    ("application", "default_data_mode"): {
        "label": "Default data mode",
        "choices": ["existing", "existing_generate", "generate"],
    },
    ("hardware", "device_mode"): {
        "label": "Device mode",
        "choices": ["auto", "cuda", "cpu"],
    },
    ("hardware", "use_amp"): {
        "label": "Automatic mixed precision",
        "description": "Usually faster and more memory efficient on CUDA.",
    },
    ("hardware", "allow_tf32"): {
        "label": "Allow TF32",
        "description": "Enables faster matrix operations on supported GPUs.",
    },
    ("hardware", "batch_per_gpu"): {
        "label": "Fallback batch per GPU",
        "minimum": 1,
    },
    ("hardware", "num_workers"): {
        "label": "DataLoader workers (Linux/other)",
        "description": "Default number of parallel data-loading processes.",
        "minimum": 0,
        "maximum": 64,
    },
    ("hardware", "num_workers_windows"): {
        "label": "DataLoader workers (Windows)",
        "description": "Parallel data-loading processes used on Windows.",
        "minimum": 0,
        "maximum": 32,
    },
    ("hardware", "persistent_workers"): {
        "label": "Keep DataLoader workers alive",
        "description": "Avoids repeated worker startup between epochs.",
    },
    ("hardware", "prefetch_factor"): {
        "label": "DataLoader prefetch factor",
        "description": "Batches queued per DataLoader worker.",
        "minimum": 1,
        "maximum": 16,
    },
    ("hardware", "gradient_clip"): {
        "label": "Gradient clipping norm",
        "minimum": 0.0,
    },
    ("hardware", "auto_batch", "enabled"): {
        "label": "Enable isolated automatic batch search",
    },
    ("hardware", "auto_batch", "minimum_per_gpu"): {
        "label": "Auto-batch minimum per GPU",
        "minimum": 1,
    },
    ("hardware", "auto_batch", "maximum_per_gpu"): {
        "label": "Auto-batch maximum per GPU",
        "minimum": 1,
    },
    ("hardware", "auto_batch", "safety_factor"): {
        "label": "Auto-batch safety factor",
        "minimum": 0.1,
        "maximum": 1.0,
    },
    ("hardware", "auto_batch", "probe_timeout_seconds"): {
        "label": "Probe timeout [s]",
        "minimum": 10,
    },
    ("hardware", "auto_batch", "maximum_training_retries"): {
        "label": "Maximum CUDA/OOM retries",
        "minimum": 0,
    },
    ("training", "base_channels"): {
        "label": "Base feature channels",
        "minimum": 4,
    },
    ("training", "learning_rate"): {
        "label": "Initial learning rate",
        "minimum": 0.0,
    },
    ("training", "weight_decay"): {
        "label": "Weight decay",
        "minimum": 0.0,
    },
    ("training", "validation_fraction"): {
        "label": "Validation fraction",
        "minimum": 0.01,
        "maximum": 0.50,
    },
    ("training", "patch_size"): {
        "label": "Training patch size [px]",
        "minimum": 32,
    },
    ("training", "augmentation"): {
        "label": "Enable augmentation",
    },
    ("training", "augmentation_strength"): {
        "label": "Augmentation strength",
        "description": (
            "Scales flip probabilities and the maximum rotation angle."
        ),
        "minimum": 0.0,
        "maximum": 1.0,
    },
    ("training", "epochs_per_round"): {
        "label": "Fallback epochs per round",
        "minimum": 1,
    },
    ("training", "new_series_per_round"): {
        "label": "Fallback new series per round",
        "minimum": 0,
    },
    ("training", "normalization"): {
        "label": "Training-image normalization",
        "choices": ["dtype", "percentile"],
    },
    ("adaptive", "enabled"): {
        "label": "Enable autonomous training strategy",
    },
    ("adaptive", "dynamic_schedule", "enabled"): {
        "label": "Enable dynamic epochs and data generation",
    },
    ("adaptive", "dynamic_schedule", "dataset_bands"): {
        "label": "Dataset-size schedule",
        "description": (
            "JSON list defining maximum_images, epochs and new_series."
        ),
    },
    ("adaptive", "dynamic_schedule", "plateau_rounds"): {
        "label": "Plateau detection rounds",
        "minimum": 1,
    },
    ("adaptive", "dynamic_schedule", "plateau_relative_improvement"): {
        "label": "Plateau relative-improvement threshold",
        "minimum": 0.0,
    },
    ("adaptive", "dynamic_schedule", "strong_relative_improvement"): {
        "label": "Strong-improvement threshold",
        "minimum": 0.0,
    },
    ("adaptive", "dynamic_schedule", "regression_relative_threshold"): {
        "label": "Regression threshold",
        "minimum": 0.0,
    },
    ("adaptive", "dynamic_batch", "enabled"): {
        "label": "Adapt batch size from measured VRAM",
    },
    ("adaptive", "dynamic_batch", "target_vram_low_percent"): {
        "label": "Lower VRAM target [%]",
        "minimum": 1.0,
        "maximum": 99.0,
    },
    ("adaptive", "dynamic_batch", "target_vram_high_percent"): {
        "label": "Upper VRAM target [%]",
        "minimum": 1.0,
        "maximum": 100.0,
    },
    ("adaptive", "dynamic_batch", "required_measurements"): {
        "label": "Confirmed VRAM measurements",
        "description": (
            "Consecutive out-of-band epochs required before batch adjustment."
        ),
        "minimum": 2,
        "maximum": 20,
    },
    ("adaptive", "dynamic_batch", "measurement_window"): {
        "label": "VRAM measurement window",
        "minimum": 2,
        "maximum": 50,
    },
    ("adaptive", "dynamic_batch", "increase_percent_per_epoch"): {
        "label": "Batch increase per epoch [%]",
        "minimum": 0.0,
        "maximum": 100.0,
    },
    ("adaptive", "dynamic_batch", "decrease_percent_per_epoch"): {
        "label": "Batch decrease per epoch [%]",
        "minimum": 0.0,
        "maximum": 100.0,
    },
    ("adaptive", "training_budget", "mode"): {
        "label": "Fair training budget",
        "choices": ["equal_samples"],
        "description": (
            "All CNN/loss candidates process the same number of samples."
        ),
    },
    ("adaptive", "training_budget", "samples_per_candidate"): {
        "label": "Samples per CNN/loss candidate",
        "description": "Use 0 to derive the budget from the dataset and epochs.",
        "minimum": 0,
    },
    ("adaptive", "training_budget", "dataset_multiplier"): {
        "label": "Dataset budget multiplier",
        "minimum": 0.01,
        "maximum": 100.0,
    },
    ("adaptive", "training_budget", "minimum_samples_per_candidate"): {
        "label": "Minimum samples per candidate",
        "minimum": 0,
    },
    ("adaptive", "training_budget", "maximum_samples_per_candidate"): {
        "label": "Maximum samples per candidate",
        "minimum": 0,
    },
    ("adaptive", "patch_curriculum", "enabled"): {
        "label": "Enable patch-size curriculum",
    },
    ("adaptive", "patch_curriculum", "sizes"): {
        "label": "Patch-size stages",
        "description": "JSON list of square patch sizes in pixels.",
    },
    ("adaptive", "patch_curriculum", "minimum_images_per_stage"): {
        "label": "Minimum images per patch stage",
        "description": "JSON list aligned with the patch-size stages.",
    },
    ("adaptive", "network_scaling", "mode"): {
        "label": "Network-width selection",
        "choices": ["fixed", "auto_vram"],
    },
    ("adaptive", "network_scaling", "profiles"): {
        "label": "VRAM-to-channel profiles",
        "description": "JSON list with minimum_vram_gb and base_channels.",
    },
    ("adaptive", "network_tournament", "mode"): {
        "label": "CNN tournament mode",
        "choices": ["all", "top_k", "winner_focus"],
    },
    ("adaptive", "network_tournament", "top_k"): {
        "label": "Top CNNs trained per round",
        "minimum": 1,
    },
    ("adaptive", "difficulty", "enabled"): {
        "label": "Adapt generator difficulty",
    },
    ("adaptive", "difficulty", "initial"): {
        "label": "Initial generator difficulty",
        "minimum": 0.0,
        "maximum": 1.0,
    },
    ("adaptive", "replay", "enabled"): {
        "label": "Enable difficulty-aware replay",
    },
    ("adaptive", "replay", "maximum_generated_images"): {
        "label": "Maximum generated images",
        "minimum": 0,
    },
    ("adaptive", "hyperparameters", "mode"): {
        "label": "Hyperparameter strategy",
        "choices": ["off", "adaptive", "evolutionary", "population"],
        "description": (
            "Population mode transfers strong parameter sets to weaker CNNs "
            "before mutation."
        ),
    },
    ("adaptive", "hyperparameters", "interval_rounds"): {
        "label": "Hyperparameter update interval [rounds]",
        "minimum": 1,
    },
    ("adaptive", "hyperparameters", "mutation_scale"): {
        "label": "Evolutionary mutation scale",
        "minimum": 0.0,
    },
    ("adaptive", "hyperparameters", "ranges"): {
        "label": "Hyperparameter search ranges",
        "description": "JSON dictionary containing [minimum, maximum] pairs.",
    },
    ("loss", "default_by_task", "denoising"): {
        "label": "Default denoising loss plugin",
    },
    ("loss", "default_by_task", "motion_artifact"): {
        "label": "Default motion-correction loss plugin",
    },
    ("loss", "default_by_task", "ring_artifact"): {
        "label": "Default ring-correction loss plugin",
    },
    ("metrics", "ssim_window"): {
        "label": "SSIM window size",
        "minimum": 3,
    },
    ("preview", "title_font_size"): {
        "label": "Preview title font size [pt]",
        "minimum": 8,
        "maximum": 72,
    },
    ("preview", "heatmap_alpha"): {
        "label": "Confidence heat-map opacity",
        "minimum": 0.0,
        "maximum": 1.0,
    },
    ("preview", "heatmap_colormap"): {
        "label": "Heat-map colormap",
        "choices": ["jet", "viridis", "magma", "plasma", "turbo"],
    },
    ("preview", "real_normalization"): {
        "label": "Real-data normalization",
        "choices": ["dtype", "percentile"],
    },
    ("preview", "real_tile_size"): {
        "label": "Real-data tile size [px]",
        "minimum": 32,
    },
    ("preview", "real_overlap"): {
        "label": "Real-data tile overlap [px]",
        "minimum": 0,
    },
    ("gui", "font"): {"label": "Interface font"},
    ("gui", "mono_font"): {"label": "Log font"},
    ("gui", "metric_interval_seconds"): {
        "label": "System-monitor interval [s]",
        "minimum": 0.25,
    },
    ("gui", "system_row_height"): {
        "label": "System-graph row height [px]",
        "minimum": 70,
    },
    ("gui", "show_header_icon"): {
        "label": "Show external header icon",
    },
    ("gui", "header_height"): {
        "label": "Fixed header height [px]",
        "minimum": 48,
        "maximum": 160,
    },
    ("gui", "header_icon_size"): {
        "label": "Header icon size [px]",
        "minimum": 16,
        "maximum": 140,
    },
    ("gui", "validation_graph_min_height"): {
        "label": "Validation-loss minimum height [px]",
        "minimum": 120,
        "maximum": 800,
    },
    ("gui", "hyperparameter_graph_min_height"): {
        "label": "Hyperparameter-graph minimum height [px]",
        "minimum": 100,
        "maximum": 800,
    },
    (
        "generator",
        "parameters",
        "motion_artifact_ct",
        "vibration_enabled",
    ): {
        "label": "Enable sub-pixel vibration",
        "description": "Sinusoidal vibration along X, Y and Z.",
    },
    (
        "generator",
        "parameters",
        "motion_artifact_ct",
        "vibration_max_pixels",
    ): {
        "label": "Maximum vibration amplitude [px]",
        "description": "Floating-point value; internally limited to 3 px.",
        "minimum": 0.0,
        "maximum": 3.0,
    },
    (
        "generator",
        "parameters",
        "noise_denoising",
        "white_noise_enabled",
    ): {"label": "Enable white noise"},
    (
        "generator",
        "parameters",
        "noise_denoising",
        "pink_noise_enabled",
    ): {"label": "Enable pink noise"},
    (
        "generator",
        "parameters",
        "noise_denoising",
        "hot_pixel_enabled",
    ): {"label": "Enable hot pixels"},
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "adaptive_enabled",
    ): {
        "label": "Enable adaptive ring parameters",
        "description": (
            "Use closed-loop difficulty and hard-sample statistics to vary "
            "ring count, intensity, width, center offset and white noise."
        ),
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "image_size_mode",
    ): {
        "label": "Synthetic image-size mode",
        "choices": ["fixed", "random_list"],
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_count",
    ): {
        "label": "Number of rings",
        "minimum": 1,
        "maximum": 100,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_radius_min_percent",
    ): {
        "label": "Minimum ring radius [% of half image]",
        "minimum": 0.0,
        "maximum": 100.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_radius_max_percent",
    ): {
        "label": "Maximum ring radius [% of half image]",
        "minimum": 1.0,
        "maximum": 150.0,
        "description": "The default 90 represents 90% radial coverage.",
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_intensity_fraction",
    ): {
        "label": "Ring intensity / mean image brightness",
        "minimum": 0.0,
        "maximum": 2.0,
        "description": "0.30 adds 30% of the mean clean-image brightness.",
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_width_pixels",
    ): {
        "label": "Mean ring width [px]",
        "minimum": 0.25,
        "maximum": 64.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_arc_span_degrees",
    ): {
        "label": "Partial-ring angular span [deg]",
        "minimum": 1.0,
        "maximum": 360.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_polarity",
    ): {
        "label": "Ring polarity",
        "choices": ["bright", "dark", "mixed"],
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "center_shift_enabled",
    ): {
        "label": "Enable ring-center displacement",
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "center_shift_max_pixels",
    ): {
        "label": "Maximum center displacement [px]",
        "minimum": 0.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "white_noise_enabled",
    ): {
        "label": "Add low-to-medium white noise",
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "image_sizes",
    ): {
        "label": "Random image-size list",
        "description": "JSON list of [height, width] pairs.",
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "include_2500_size",
    ): {
        "label": "Include 2500 × 2500 images",
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_count_jitter",
    ): {
        "label": "Random ring-count deviation",
        "minimum": 0,
        "maximum": 50,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_intensity_jitter_fraction",
    ): {
        "label": "Ring-intensity jitter fraction",
        "minimum": 0.0,
        "maximum": 1.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_width_jitter_pixels",
    ): {
        "label": "Ring-width jitter [px]",
        "minimum": 0.0,
        "maximum": 32.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_full_circle_probability",
    ): {
        "label": "Probability of complete rings",
        "minimum": 0.0,
        "maximum": 1.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_angular_modulation",
    ): {
        "label": "Angular intensity modulation",
        "minimum": 0.0,
        "maximum": 1.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_radial_wobble_pixels",
    ): {
        "label": "Radial ring wobble [px]",
        "minimum": 0.0,
        "maximum": 20.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "ring_dark_probability",
    ): {
        "label": "Dark-ring probability in mixed mode",
        "minimum": 0.0,
        "maximum": 1.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "paired_band_probability",
    ): {
        "label": "Probability of adjacent opposite band",
        "minimum": 0.0,
        "maximum": 1.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "paired_band_offset_pixels",
    ): {
        "label": "Adjacent-band offset [px]",
        "minimum": 0.0,
        "maximum": 32.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "white_noise_std_min",
    ): {
        "label": "Minimum white-noise standard deviation",
        "minimum": 0.0,
        "maximum": 0.25,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "white_noise_std_max",
    ): {
        "label": "Maximum white-noise standard deviation",
        "minimum": 0.0,
        "maximum": 0.25,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "gt_mask_min_contrast",
    ): {
        "label": "Minimum GT-mask contrast",
        "minimum": 0.0,
        "maximum": 1.0,
    },
    (
        "generator",
        "parameters",
        "ring_artifact_ct",
        "gt_mask_percentile",
    ): {
        "label": "GT-mask contrast percentile",
        "minimum": 0.0,
        "maximum": 100.0,
    },
    ("generator", "num_workers_gen"): {
        "label": "CPU generator workers",
        "description": (
            "Independent CPU processes generating training series in parallel."
        ),
        "minimum": 1,
        "maximum": 64,
    },
    ("performance", "enabled"): {
        "label": "Enable detailed performance profiling",
    },
    ("performance", "resource_sample_interval_seconds"): {
        "label": "Hardware sampling interval [s]",
        "minimum": 0.2,
        "maximum": 30.0,
    },
    ("performance", "cuda_timing_sample_every_batches"): {
        "label": "CUDA timing sample interval [batches]",
        "description": (
            "Profiles representative batches without synchronizing every step."
        ),
        "minimum": 1,
        "maximum": 1000,
    },
    ("performance", "log_detailed_epoch_metrics"): {
        "label": "Write detailed epoch-performance metrics",
    },
}

COLOR_LABELS = {
    "background": "Window background",
    "panel": "Cards and panels",
    "panel_alt": "Secondary panels",
    "input": "Input fields",
    "text": "Primary text",
    "muted": "Secondary text",
    "border": "Dark border",
    "moonlight": "Moonlight-blue border",
    "moonlight_active": "Active border",
    "accent": "Accent",
    "success": "Success",
    "warning": "Warning",
    "danger": "Error / stop",
    "log_background": "Log background",
    "graph_background": "Graph background",
    "gpu_curve": "GPU curve",
    "vram_curve": "VRAM curve",
    "cpu_curve": "CPU curve",
    "ram_curve": "RAM curve",
    "progress_scanner": "Scanner glow",
    "progress_core": "Scanner core",
    "hyperparameter_curve": "Hyperparameter curve",
}


def humanize(name: str) -> str:
    """Convert one snake-case key to a readable label."""
    return name.replace("_", " ").strip().title()


def field_metadata(path: Iterable[str], value: Any) -> Dict[str, Any]:
    """Return rendering metadata for one configuration value."""
    key_path = tuple(path)
    metadata = dict(FIELD_SCHEMA.get(key_path, {}))
    if key_path and key_path[0] == "colors":
        metadata.setdefault("label", COLOR_LABELS.get(key_path[-1]))
        metadata["widget"] = "color"
    metadata.setdefault("label", humanize(key_path[-1]))
    metadata.setdefault("description", "")
    if "widget" not in metadata:
        if isinstance(value, bool):
            metadata["widget"] = "boolean"
        elif "choices" in metadata:
            metadata["widget"] = "choice"
        elif isinstance(value, int) and not isinstance(value, bool):
            metadata["widget"] = "integer"
        elif isinstance(value, float):
            metadata["widget"] = "float"
        elif isinstance(value, (list, dict)):
            metadata["widget"] = "json"
        else:
            metadata["widget"] = "text"
    return metadata
