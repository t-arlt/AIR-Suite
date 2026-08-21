"""Trainer-specific and shared GUI widgets."""

from __future__ import annotations

from typing import Any, Dict

from air_core.gui.widgets import (
    KnightRiderProgressBar,
    ScrollableFrame,
    blend_hex_colors,
)


class PngHeaderIcon:
    """Load and scale the external header icon without an extra border."""

    def __init__(self, parent: Any, configuration: Dict[str, Any]) -> None:
        import os
        import tkinter as tk

        from PIL import Image, ImageTk

        from air_trainer.core.paths import project_root

        self.tk = tk
        self.Image = Image
        self.ImageTk = ImageTk
        self.configuration = configuration
        self.path = os.path.join(
            project_root(),
            "air_trainer",
            "assets",
            "icon.png",
        )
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
        """Delegate geometry management to the underlying label."""
        self.label.grid(**kwargs)

    def grid_remove(self) -> None:
        """Hide the icon while retaining its grid position."""
        self.label.grid_remove()

    def place(self, **kwargs: Any) -> None:
        """Delegate absolute/relative placement to the underlying label."""
        self.label.place(**kwargs)

    def place_forget(self) -> None:
        """Hide a placed icon."""
        self.label.place_forget()

    def apply_theme(self, configuration: Dict[str, Any]) -> None:
        """Reload the PNG at the configured fixed header size."""
        self.configuration = configuration
        colors = configuration["colors"]
        requested = max(
            16,
            int(configuration["gui"].get("header_icon_size", 54)),
        )
        header_height = max(
            32,
            int(configuration["gui"].get("header_height", 66)),
        )
        size = min(requested, max(16, header_height - 8))
        self.label.configure(
            background=colors["panel_alt"],
            width=size,
            height=size,
            borderwidth=0,
            highlightthickness=0,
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
            self.label.configure(
                image="",
                text="",
                width=size,
                height=size,
            )
