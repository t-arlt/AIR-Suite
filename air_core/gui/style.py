"""Clam-based, fully color-controlled application style."""

from __future__ import annotations

from typing import Any, Dict


def apply_ttk_theme(root: Any, configuration: Dict[str, Any]) -> Any:
    """Apply the current palette without native Windows theme elements."""
    import tkinter as tk
    from tkinter import ttk

    colors = configuration["colors"]
    gui = configuration["gui"]
    font = str(gui["font"])
    root.configure(background=colors["background"])
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError as exc:
        raise RuntimeError(
            "The platform-independent ttk theme 'clam' is unavailable."
        ) from exc
    style.configure(
        ".",
        background=colors["background"],
        foreground=colors["text"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        font=(font, 9),
    )
    style.configure(
        "TFrame",
        background=colors["background"],
        borderwidth=0,
        relief="flat",
    )
    style.configure(
        "Card.TFrame",
        background=colors["panel"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        borderwidth=1,
        relief="solid",
    )
    style.configure(
        "Inner.TFrame",
        background=colors["panel"],
        borderwidth=0,
        relief="flat",
    )
    style.configure(
        "Header.TFrame",
        background=colors["panel_alt"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        borderwidth=1,
        relief="solid",
    )
    style.configure(
        "TLabel",
        background=colors["background"],
        foreground=colors["text"],
    )
    style.configure(
        "Card.TLabel",
        background=colors["panel"],
        foreground=colors["text"],
    )
    style.configure(
        "CompactTitle.TLabel",
        background=colors["panel_alt"],
        foreground=colors["text"],
        font=(font, 13, "bold"),
    )
    style.configure(
        "CompactSub.TLabel",
        background=colors["panel_alt"],
        foreground=colors["muted"],
        font=(font, 8),
    )
    style.configure(
        "InfoName.TLabel",
        background=colors["panel"],
        foreground=colors["muted"],
        font=(font, 8),
    )
    style.configure(
        "InfoValue.TLabel",
        background=colors["panel"],
        foreground=colors["text"],
        font=(font, 10, "bold"),
    )
    style.configure(
        "Status.TLabel",
        background=colors["panel_alt"],
        foreground=colors["success"],
        font=(font, 9, "bold"),
    )
    style.configure(
        "TLabelFrame",
        background=colors["panel"],
        foreground=colors["text"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        borderwidth=1,
        relief="solid",
    )
    style.configure(
        "TLabelFrame.Label",
        background=colors["panel"],
        foreground=colors["moonlight_active"],
        font=(font, 9, "bold"),
    )
    style.configure(
        "TEntry",
        fieldbackground=colors["input"],
        background=colors["input"],
        foreground=colors["text"],
        insertcolor=colors["text"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        borderwidth=1,
        relief="solid",
        padding=(6, 4),
    )
    style.map(
        "TEntry",
        bordercolor=[
            ("focus", colors["moonlight_active"]),
            ("!focus", colors["moonlight"]),
        ],
        lightcolor=[("focus", colors["moonlight_active"])],
        darkcolor=[("focus", colors["moonlight_active"])],
    )
    style.configure(
        "TCombobox",
        fieldbackground=colors["input"],
        background=colors["panel_alt"],
        foreground=colors["text"],
        arrowcolor=colors["text"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        padding=(6, 4),
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", colors["input"])],
        selectbackground=[("readonly", colors["accent"])],
        selectforeground=[("readonly", "#ffffff")],
    )
    style.configure(
        "TButton",
        background=colors["panel_alt"],
        foreground=colors["text"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        borderwidth=1,
        relief="solid",
        padding=(10, 6),
    )
    style.map(
        "TButton",
        background=[("active", colors["border"])],
        bordercolor=[
            ("active", colors["moonlight_active"]),
            ("focus", colors["moonlight_active"]),
        ],
    )
    style.configure(
        "Accent.TButton",
        background=colors["accent"],
        foreground="#ffffff",
        bordercolor=colors["moonlight_active"],
    )
    style.map(
        "Accent.TButton",
        background=[("active", colors["moonlight_active"])],
    )
    style.configure(
        "Danger.TButton",
        background=colors["danger"],
        foreground="#ffffff",
        bordercolor=colors["moonlight"],
    )
    style.configure(
        "TCheckbutton",
        background=colors["panel"],
        foreground=colors["text"],
        indicatorcolor=colors["input"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        padding=(3, 2),
    )
    style.map(
        "TCheckbutton",
        background=[("active", colors["panel"])],
        indicatorcolor=[
            ("selected", colors["accent"]),
            ("!selected", colors["input"]),
        ],
    )
    style.configure(
        "Treeview",
        background=colors["input"],
        fieldbackground=colors["input"],
        foreground=colors["text"],
        rowheight=25,
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        borderwidth=0,
        relief="flat",
    )
    style.configure(
        "Treeview.Heading",
        background=colors["panel_alt"],
        foreground=colors["text"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        font=(font, 8, "bold"),
        relief="solid",
    )
    style.map(
        "Treeview",
        background=[("selected", colors["accent"])],
    )
    style.configure(
        "TNotebook",
        background=colors["background"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        borderwidth=1,
        relief="solid",
        tabmargins=(4, 4, 4, 0),
    )
    style.configure(
        "TNotebook.Tab",
        background=colors["panel_alt"],
        foreground=colors["text"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        padding=(9, 5),
    )
    style.map(
        "TNotebook.Tab",
        background=[
            ("selected", colors["accent"]),
            ("active", colors["border"]),
        ],
        foreground=[("selected", "#ffffff")],
    )
    style.configure(
        "Vertical.TScrollbar",
        background=colors["panel_alt"],
        troughcolor=colors["input"],
        bordercolor=colors["moonlight"],
        lightcolor=colors["moonlight"],
        darkcolor=colors["moonlight"],
        arrowcolor=colors["text"],
        borderwidth=1,
        relief="solid",
    )
    style.configure(
        "TPanedwindow",
        background=colors["background"],
        bordercolor=colors["background"],
        sashwidth=5,
    )
    return style
