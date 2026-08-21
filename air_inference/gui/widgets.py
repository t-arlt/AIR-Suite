"""Specialized Tk widgets for AIR Inference Studio."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional


class InferenceHeaderIcon:
    """Load and scale the external inference icon without a border."""

    def __init__(self, parent: Any, configuration: Dict[str, Any]) -> None:
        import tkinter as tk

        from PIL import Image, ImageTk

        from air_inference.config.paths import inference_icon_path

        self.Image = Image
        self.ImageTk = ImageTk
        self.configuration = configuration
        self.path = inference_icon_path()
        self.photo: Any = None
        self.label = tk.Label(
            parent,
            borderwidth=0,
            relief="flat",
            highlightthickness=0,
            anchor="center",
        )
        self.apply_theme(configuration)

    def grid(self, **kwargs: Any) -> None:
        self.label.grid(**kwargs)

    def apply_theme(self, configuration: Dict[str, Any]) -> None:
        self.configuration = configuration
        colors = configuration["colors"]
        requested = max(16, int(configuration["gui"]["header_icon_size"]))
        header_height = max(32, int(configuration["gui"]["header_height"]))
        size = min(requested, max(16, header_height - 8))
        self.label.configure(
            background=colors["panel_alt"],
            width=size,
            height=size,
        )
        try:
            with self.Image.open(self.path) as source:
                image = source.convert("RGBA")
                alpha = image.getchannel("A")
                bounds = alpha.getbbox()
                if bounds is not None:
                    image = image.crop(bounds)
                resampling = getattr(self.Image, "Resampling", self.Image)
                image.thumbnail((size, size), resampling.LANCZOS)
                canvas = self.Image.new("RGBA", (size, size), (0, 0, 0, 0))
                left = (size - image.width) // 2
                top = (size - image.height) // 2
                canvas.alpha_composite(image, (left, top))
                self.photo = self.ImageTk.PhotoImage(canvas)
            self.label.configure(image=self.photo, text="")
        except Exception:
            self.photo = None
            self.label.configure(image="", text="")


class ZoomableImageCanvas:
    """Scrollable, pannable and zoomable PNG preview canvas."""

    def __init__(self, parent: Any, configuration: Dict[str, Any]) -> None:
        import tkinter as tk
        from tkinter import ttk

        from PIL import Image, ImageTk

        self.tk = tk
        self.Image = Image
        self.ImageTk = ImageTk
        self.configuration = configuration
        self.frame = ttk.Frame(parent, style="Inner.TFrame")
        self.frame.rowconfigure(0, weight=1)
        self.frame.columnconfigure(0, weight=1)
        colors = configuration["colors"]
        self.canvas = tk.Canvas(
            self.frame,
            background=colors["graph_background"],
            borderwidth=0,
            highlightthickness=0,
            xscrollincrement=1,
            yscrollincrement=1,
        )
        self.horizontal = ttk.Scrollbar(
            self.frame,
            orient="horizontal",
            command=self.canvas.xview,
        )
        self.vertical = ttk.Scrollbar(
            self.frame,
            orient="vertical",
            command=self.canvas.yview,
        )
        self.canvas.configure(
            xscrollcommand=self.horizontal.set,
            yscrollcommand=self.vertical.set,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vertical.grid(row=0, column=1, sticky="ns")
        self.horizontal.grid(row=1, column=0, sticky="ew")
        self.original: Optional[Any] = None
        self.photo: Any = None
        self.image_item: Optional[int] = None
        self.path = ""
        self.scale = 1.0
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", self._wheel_linux)
        self.canvas.bind("<Button-5>", self._wheel_linux)
        self.canvas.bind("<ButtonPress-1>", self._pan_start)
        self.canvas.bind("<B1-Motion>", self._pan_move)
        self.canvas.bind("<Configure>", self._configure)

    def grid(self, **kwargs: Any) -> None:
        self.frame.grid(**kwargs)

    def bind_open(self, callback: Any) -> None:
        self.canvas.bind("<Double-Button-1>", callback)

    def apply_theme(self, configuration: Dict[str, Any]) -> None:
        self.configuration = configuration
        self.canvas.configure(
            background=configuration["colors"]["graph_background"]
        )

    def load(self, path: str, fit: bool = True) -> None:
        self.path = path
        with self.Image.open(path) as image:
            self.original = image.convert("RGB").copy()
        self.scale = 1.0
        if fit:
            self.fit_to_window()
        else:
            self._render()

    def clear(self, message: str = "Preview will appear here.") -> None:
        self.original = None
        self.photo = None
        self.canvas.delete("all")
        colors = self.configuration["colors"]
        self.canvas.create_text(
            max(10, self.canvas.winfo_width() // 2),
            max(10, self.canvas.winfo_height() // 2),
            text=message,
            fill=colors["muted"],
            font=(self.configuration["gui"]["font"], 11),
        )
        self.canvas.configure(scrollregion=(0, 0, 1, 1))

    def fit_to_window(self) -> None:
        if self.original is None:
            return
        width = max(100, self.canvas.winfo_width() - 18)
        height = max(100, self.canvas.winfo_height() - 18)
        self.scale = min(
            width / max(1, self.original.width),
            height / max(1, self.original.height),
            1.0,
        )
        self._render()

    def actual_size(self) -> None:
        self.scale = 1.0
        self._render()

    def zoom_in(self) -> None:
        """Zoom around the center of the visible canvas."""
        self._zoom_at(
            float(self.configuration["gui"].get("preview_zoom_step", 1.2)),
            self.canvas.winfo_width() / 2.0,
            self.canvas.winfo_height() / 2.0,
        )

    def zoom_out(self) -> None:
        """Zoom out around the center of the visible canvas."""
        step = float(
            self.configuration["gui"].get("preview_zoom_step", 1.2)
        )
        self._zoom_at(
            1.0 / max(1.01, step),
            self.canvas.winfo_width() / 2.0,
            self.canvas.winfo_height() / 2.0,
        )

    def _zoom_at(self, factor: float, x: float, y: float) -> None:
        if self.original is None:
            return
        old_scale = self.scale
        old_width = max(1.0, self.original.width * old_scale)
        old_height = max(1.0, self.original.height * old_scale)
        canvas_x = self.canvas.canvasx(x)
        canvas_y = self.canvas.canvasy(y)
        relative_x = canvas_x / old_width
        relative_y = canvas_y / old_height
        self.scale = max(0.05, min(8.0, old_scale * factor))
        self._render()
        new_width = max(1.0, self.original.width * self.scale)
        new_height = max(1.0, self.original.height * self.scale)
        target_x = relative_x * new_width - x
        target_y = relative_y * new_height - y
        max_x = max(1.0, new_width - self.canvas.winfo_width())
        max_y = max(1.0, new_height - self.canvas.winfo_height())
        self.canvas.xview_moveto(max(0.0, min(1.0, target_x / max_x)))
        self.canvas.yview_moveto(max(0.0, min(1.0, target_y / max_y)))

    def _render(self) -> None:
        if self.original is None:
            return
        width = max(1, int(round(self.original.width * self.scale)))
        height = max(1, int(round(self.original.height * self.scale)))
        resampling = getattr(self.Image, "Resampling", self.Image)
        image = self.original.resize((width, height), resampling.LANCZOS)
        self.photo = self.ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.image_item = self.canvas.create_image(
            0,
            0,
            image=self.photo,
            anchor="nw",
        )
        self.canvas.configure(scrollregion=(0, 0, width, height))

    def _wheel(self, event: Any) -> None:
        step = float(
            self.configuration["gui"].get("preview_zoom_step", 1.2)
        )
        factor = step if event.delta > 0 else 1.0 / max(1.01, step)
        self._zoom_at(factor, event.x, event.y)

    def _wheel_linux(self, event: Any) -> None:
        step = float(
            self.configuration["gui"].get("preview_zoom_step", 1.2)
        )
        factor = step if event.num == 4 else 1.0 / max(1.01, step)
        self._zoom_at(factor, event.x, event.y)

    def _pan_start(self, event: Any) -> None:
        self.canvas.scan_mark(event.x, event.y)

    def _pan_move(self, event: Any) -> None:
        self.canvas.scan_dragto(event.x, event.y, gain=1)

    def _configure(self, _event: Any) -> None:
        if self.original is not None and self.scale <= 1.0:
            self.fit_to_window()
