"""Indexed preview generation without GUI-backend dependencies."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from air_trainer.constants import TASK_DENOISING, TASK_RING

_PREVIEW_PATTERN = re.compile(r"^preview_(\d+)_", re.IGNORECASE)


def _font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    """Load a scalable common font, falling back to Pillow's bitmap font."""
    candidates = (
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "arialbd.ttf" if bold else "arial.ttf",
        "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf",
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, max(8, int(size)))
        except OSError:
            continue
    return ImageFont.load_default()


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    return cleaned[:80] or "preview"


def next_preview_path(
    preview_root: str,
    source_kind: str,
    network_name: str,
    epoch: int,
    source_name: str = "",
) -> str:
    """Return a persistent, monotonically indexed preview filename."""
    os.makedirs(preview_root, exist_ok=True)
    maximum = 0
    for filename in os.listdir(preview_root):
        match = _PREVIEW_PATTERN.match(filename)
        if match:
            maximum = max(maximum, int(match.group(1)))
    index = maximum + 1
    parts = [
        f"preview_{index:06d}",
        _slug(source_kind),
    ]
    if source_name:
        parts.append(_slug(source_name))
    parts.extend(
        [
            _slug(network_name),
            f"epoch_{max(0, int(epoch)):06d}",
        ]
    )
    return os.path.join(preview_root, "_".join(parts) + ".png")


def confidence_from_probability(probability: np.ndarray) -> np.ndarray:
    """Convert a binary-head probability into per-pixel model confidence."""
    work = np.clip(np.asarray(probability, dtype=np.float32), 0.0, 1.0)
    return np.clip(2.0 * np.abs(work - 0.5), 0.0, 1.0)


def _gray_rgb(array: np.ndarray) -> np.ndarray:
    work = np.clip(np.asarray(array, dtype=np.float32), 0.0, 1.0)
    gray = np.rint(work * 255.0).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=-1)


def _heatmap_rgb(array: np.ndarray, colormap: str) -> np.ndarray:
    from matplotlib import colormaps

    work = np.clip(np.asarray(array, dtype=np.float32), 0.0, 1.0)
    try:
        cmap = colormaps.get_cmap(str(colormap))
    except ValueError:
        cmap = colormaps.get_cmap("jet")
    rgba = cmap(work)
    return np.rint(rgba[..., :3] * 255.0).astype(np.uint8)


def _overlay(
    base: np.ndarray,
    confidence: np.ndarray,
    colormap: str,
    alpha: float,
) -> np.ndarray:
    base_rgb = _gray_rgb(base).astype(np.float32)
    heat_rgb = _heatmap_rgb(confidence, colormap).astype(np.float32)
    blend = float(np.clip(alpha, 0.0, 1.0))
    result = (1.0 - blend) * base_rgb + blend * heat_rgb
    return np.clip(np.rint(result), 0.0, 255.0).astype(np.uint8)


def _resize_rgb(array: np.ndarray, width: int) -> Image.Image:
    image = Image.fromarray(array, mode="RGB")
    target_height = max(1, int(round(image.height * width / image.width)))
    resampling = getattr(Image, "Resampling", Image)
    return image.resize((width, target_height), resampling.LANCZOS)


def _panel(
    array: Optional[np.ndarray],
    title: str,
    width: int,
    title_size: int,
    background: str,
    foreground: str,
    placeholder: str = "",
) -> Image.Image:
    title_height = max(38, int(round(title_size * 1.8)))
    if array is None:
        target_height = width
        image = Image.new("RGB", (width, target_height), background)
        draw = ImageDraw.Draw(image)
        placeholder_font = _font(max(12, title_size - 3), bold=False)
        text = placeholder or "Not available"
        bbox = draw.multiline_textbbox(
            (0, 0),
            text,
            font=placeholder_font,
            align="center",
            spacing=6,
        )
        x_value = (width - (bbox[2] - bbox[0])) // 2
        y_value = (target_height - (bbox[3] - bbox[1])) // 2
        draw.multiline_text(
            (x_value, y_value),
            text,
            fill=foreground,
            font=placeholder_font,
            align="center",
            spacing=6,
        )
    else:
        image = _resize_rgb(_gray_rgb(array), width)
    canvas = Image.new(
        "RGB",
        (width, image.height + title_height),
        background,
    )
    canvas.paste(image, (0, title_height))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (12, max(4, (title_height - title_size) // 2 - 2)),
        title,
        fill=foreground,
        font=_font(title_size),
    )
    return canvas


def _overlay_panel(
    restored: np.ndarray,
    confidence: np.ndarray,
    title: str,
    width: int,
    title_size: int,
    background: str,
    foreground: str,
    colormap: str,
    alpha: float,
) -> Image.Image:
    image = _resize_rgb(
        _overlay(restored, confidence, colormap, alpha),
        width,
    )
    title_height = max(38, int(round(title_size * 1.8)))
    canvas = Image.new(
        "RGB",
        (width, image.height + title_height),
        background,
    )
    canvas.paste(image, (0, title_height))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (12, max(4, (title_height - title_size) // 2 - 2)),
        title,
        fill=foreground,
        font=_font(title_size),
    )
    return canvas


def save_restoration_preview(
    path: str,
    input_image: np.ndarray,
    target: Optional[np.ndarray],
    restored: np.ndarray,
    confidence: np.ndarray,
    task: str,
    configuration: Dict[str, Any],
    source_label: str = "",
) -> None:
    """Save input, optional GT, correction and confidence overlay."""
    preview = configuration.get("preview", {})
    colors = configuration.get("colors", {})
    width = max(160, int(preview.get("panel_width", 480)))
    title_size = max(8, int(preview.get("title_font_size", 24)))
    background = str(colors.get("graph_background", "#0c1521"))
    foreground = str(colors.get("text", "#e8eef7"))
    colormap = str(preview.get("heatmap_colormap", "jet"))
    alpha = float(preview.get("heatmap_alpha", 0.42))
    if task == TASK_DENOISING:
        corrected_title = "Denoised"
    elif task == TASK_RING:
        corrected_title = "Ring corrected"
    else:
        corrected_title = "Motion corrected"
    overlay_title = "Network confidence · semi-transparent jet overlay"
    if source_label:
        overlay_title += f" · {source_label}"
    panels: List[Image.Image] = [
        _panel(
            input_image,
            "Input",
            width,
            title_size,
            background,
            foreground,
        ),
        _panel(
            target,
            "Ground Truth",
            width,
            title_size,
            background,
            foreground,
            placeholder="Not available\nfor real data",
        ),
        _panel(
            restored,
            corrected_title,
            width,
            title_size,
            background,
            foreground,
        ),
        _overlay_panel(
            restored,
            confidence,
            overlay_title,
            width,
            title_size,
            background,
            foreground,
            colormap,
            alpha,
        ),
    ]
    height = max(panel.height for panel in panels)
    total_width = sum(panel.width for panel in panels)
    result = Image.new("RGB", (total_width, height), background)
    left = 0
    for panel in panels:
        result.paste(panel, (left, 0))
        left += panel.width
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = f"{path}.tmp"
    result.save(temporary, format="PNG")
    os.replace(temporary, path)


def save_validation_preview(
    path: str,
    input_image: np.ndarray,
    target: np.ndarray,
    restored: np.ndarray,
    mask_probability: np.ndarray,
    task: str,
    configuration: Optional[Dict[str, Any]] = None,
) -> None:
    """Compatibility wrapper for validation-preview callers."""
    if configuration is None:
        configuration = {
            "preview": {
                "panel_width": 420,
                "title_font_size": 18,
                "heatmap_alpha": 0.42,
                "heatmap_colormap": "jet",
            },
            "colors": {
                "graph_background": "#0c1521",
                "text": "#e8eef7",
            },
        }
    save_restoration_preview(
        path,
        input_image,
        target,
        restored,
        confidence_from_probability(mask_probability),
        task,
        configuration,
    )
