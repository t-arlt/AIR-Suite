"""Custom Tkinter widgets used by the training studio."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


def blend_hex_colors(background: str, foreground: str, amount: float) -> str:
    """Blend two #RRGGBB colors."""
    amount = float(np.clip(amount, 0.0, 1.0))
    background_rgb = tuple(
        int(background[index:index + 2], 16) for index in (1, 3, 5)
    )
    foreground_rgb = tuple(
        int(foreground[index:index + 2], 16) for index in (1, 3, 5)
    )
    mixed = tuple(
        int(round(base + (target - base) * amount))
        for base, target in zip(background_rgb, foreground_rgb)
    )
    return "#{:02x}{:02x}{:02x}".format(*mixed)


class KnightRiderProgressBar:
    """Compact bidirectional scanner with a soft configurable glow."""

    def __init__(self, parent: Any, configuration: Dict[str, Any]) -> None:
        import tkinter as tk

        self.tk = tk
        self.configuration = configuration
        self.canvas = tk.Canvas(parent, borderwidth=0, relief="flat")
        self.running = False
        self.after_id: Any = None
        self.position = 0.0
        self.direction = 1.0
        self.interval_ms = 18
        self.canvas.bind("<Configure>", self._redraw)
        self.apply_theme(configuration)

    def grid(self, **kwargs: Any) -> None:
        self.canvas.grid(**kwargs)

    def apply_theme(self, configuration: Dict[str, Any]) -> None:
        self.configuration = configuration
        colors = configuration["colors"]
        gui = configuration["gui"]
        self.interval_ms = max(8, int(gui["progress_interval_ms"]))
        self.canvas.configure(
            height=max(4, int(gui["progress_height"])),
            background=colors["input"],
            highlightthickness=1,
            highlightbackground=colors["moonlight"],
            highlightcolor=colors["moonlight_active"],
        )
        self._redraw()

    def start(self, interval: Optional[int] = None) -> None:
        if interval is not None:
            self.interval_ms = max(8, int(interval))
        if self.running:
            return
        self.running = True
        self._animate()

    def stop(self) -> None:
        self.running = False
        if self.after_id is not None:
            try:
                self.canvas.after_cancel(self.after_id)
            except self.tk.TclError:
                pass
        self.after_id = None
        self.position = 0.0
        self.direction = 1.0
        self._redraw()

    def _animate(self) -> None:
        if not self.running:
            return
        gui = self.configuration["gui"]
        width = max(1, self.canvas.winfo_width())
        scanner_width = max(
            24.0,
            width * float(gui["progress_scanner_fraction"]),
        )
        travel = max(1.0, width - scanner_width)
        step = max(2.0, width * 0.008)
        self.position += self.direction * step
        if self.position >= travel:
            self.position = travel
            self.direction = -1.0
        elif self.position <= 0.0:
            self.position = 0.0
            self.direction = 1.0
        self._redraw()
        self.after_id = self.canvas.after(self.interval_ms, self._animate)

    def _redraw(self, _event: Any = None) -> None:
        colors = self.configuration["colors"]
        gui = self.configuration["gui"]
        self.canvas.delete("all")
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        self.canvas.create_rectangle(
            0,
            0,
            width,
            height,
            fill=colors["input"],
            outline="",
        )
        center_y = height / 2.0
        self.canvas.create_line(
            7,
            center_y,
            max(7, width - 7),
            center_y,
            fill=blend_hex_colors(
                colors["input"],
                colors["moonlight"],
                0.25,
            ),
            width=max(2, height // 5),
        )
        if not self.running:
            return
        scanner_width = max(
            24.0,
            width * float(gui["progress_scanner_fraction"]),
        )
        segment_count = max(5, int(gui["progress_glow_segments"]))
        segment_width = scanner_width / segment_count
        for index in range(segment_count):
            normalized = (index + 0.5) / segment_count
            distance = abs(normalized - 0.5) * 2.0
            intensity = max(0.0, 1.0 - distance**1.65)
            color = blend_hex_colors(
                colors["input"],
                colors["progress_scanner"],
                0.16 + 0.84 * intensity,
            )
            x_start = self.position + index * segment_width
            x_end = x_start + segment_width + 1.0
            inset = max(2.0, height * (0.18 - 0.08 * intensity))
            self.canvas.create_rectangle(
                x_start,
                inset,
                x_end,
                height - inset,
                fill=color,
                outline="",
            )
        core_x = self.position + scanner_width / 2.0
        self.canvas.create_line(
            core_x,
            2,
            core_x,
            max(2, height - 2),
            fill=colors["progress_core"],
            width=2,
        )


class ScrollableFrame:
    """A themed frame with a vertical scrollbar."""

    def __init__(self, parent: Any, configuration: Dict[str, Any]) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.configuration = configuration
        colors = configuration["colors"]
        self.frame = ttk.Frame(parent, style="Card.TFrame")
        self.canvas = tk.Canvas(
            self.frame,
            background=colors["panel"],
            highlightthickness=1,
            highlightbackground=colors["moonlight"],
            borderwidth=0,
        )
        self.scrollbar = ttk.Scrollbar(
            self.frame,
            orient="vertical",
            command=self.canvas.yview,
        )
        self.content = ttk.Frame(
            self.canvas,
            style="Card.TFrame",
            padding=10,
        )
        self.window_id = self.canvas.create_window(
            (0, 0),
            window=self.content,
            anchor="nw",
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.content.bind("<Configure>", self._update_scroll_region)
        self.canvas.bind("<Configure>", self._update_scroll_region)

    def pack(self, **kwargs: Any) -> None:
        self.frame.pack(**kwargs)

    def grid(self, **kwargs: Any) -> None:
        self.frame.grid(**kwargs)

    def apply_theme(self, configuration: Dict[str, Any]) -> None:
        self.configuration = configuration
        colors = configuration["colors"]
        self.canvas.configure(
            background=colors["panel"],
            highlightbackground=colors["moonlight"],
        )

    def _update_scroll_region(self, _event: Any = None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self.canvas.itemconfigure(
            self.window_id,
            width=max(1, self.canvas.winfo_width()),
        )
