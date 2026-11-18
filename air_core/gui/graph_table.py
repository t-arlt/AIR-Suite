"""Read-only graph data tables with optional CSV export.

The GUI never writes a CSV until the user explicitly chooses Export CSV.
This module uses only Tkinter and the Python standard library.
"""

from __future__ import annotations

import csv
import math
from typing import Any, Callable, List, Sequence, Tuple


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return format(value, ".10g")
    return str(value)


def show_graph_table(
    parent: Any,
    title: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    description: str = "",
) -> Any:
    """Show sampled numeric graph series and offer a CSV export."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    window = tk.Toplevel(parent)
    window.title(f"Graph data - {title}")
    window.geometry("940x540")
    window.minsize(600, 320)
    window.transient(parent.winfo_toplevel())
    outer = ttk.Frame(window, padding=10)
    outer.pack(fill="both", expand=True)
    ttk.Label(outer, text=title, style="CompactTitle.TLabel").pack(
        anchor="w", pady=(0, 5)
    )
    if description:
        ttk.Label(outer, text=description, wraplength=880).pack(
            anchor="w", pady=(0, 8)
        )
    container = ttk.Frame(outer)
    container.pack(fill="both", expand=True)
    container.columnconfigure(0, weight=1)
    container.rowconfigure(0, weight=1)
    identifiers = tuple(f"col_{index}" for index in range(len(columns)))
    table = ttk.Treeview(
        container, columns=identifiers, show="headings", selectmode="browse"
    )
    for index, (identifier, name) in enumerate(zip(identifiers, columns)):
        table.heading(identifier, text=name)
        table.column(identifier, width=115 if index else 95, minwidth=65)
    table.grid(row=0, column=0, sticky="nsew")
    vertical = ttk.Scrollbar(container, orient="vertical", command=table.yview)
    horizontal = ttk.Scrollbar(
        container, orient="horizontal", command=table.xview
    )
    table.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
    vertical.grid(row=0, column=1, sticky="ns")
    horizontal.grid(row=1, column=0, sticky="ew")
    for row in rows:
        table.insert("", "end", values=tuple(_cell(value) for value in row))
    if not rows:
        ttk.Label(outer, text="No measurements available yet.").pack(
            anchor="w", pady=(6, 0)
        )
    footer = ttk.Frame(outer)
    footer.pack(fill="x", pady=(10, 0))
    ttk.Label(footer, text=f"{len(rows)} data rows").pack(side="left")

    def export_csv() -> None:
        filename = filedialog.asksaveasfilename(
            parent=window,
            title="Export graph data to CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*")],
        )
        if not filename:
            return
        try:
            with open(filename, "w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                writer.writerow(columns)
                writer.writerows([_cell(value) for value in row] for row in rows)
        except OSError as exc:
            messagebox.showerror("CSV export", str(exc), parent=window)

    ttk.Button(
        footer, text="Export CSV", command=export_csv,
        state="normal" if rows else "disabled",
    ).pack(side="right", padx=(6, 0))
    ttk.Button(footer, text="Close", command=window.destroy).pack(side="right")
    return window


def bind_graph_table(
    graph: Any,
    title: str,
    provider: Callable[[], Tuple[Sequence[str], Sequence[Sequence[Any]]]],
    description: str = "",
) -> None:
    """Bind a left-click on a Matplotlib/Tk canvas to the series table."""

    def open_table(_event: Any = None) -> None:
        columns, rows = provider()
        show_graph_table(graph.frame, title, columns, rows, description)

    graph.widget.bind("<Button-1>", open_table, add="+")
    graph.widget.configure(cursor="hand2")
