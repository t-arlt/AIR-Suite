"""Graphical launcher for AIR Trainer and AIR Inference."""

from __future__ import annotations

import os
import subprocess
import sys
import webbrowser
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from air_suite.environment import (
    STATUS_MISSING,
    STATUS_OK,
    STATUS_WARNING,
    EnvironmentStatus,
    collect_system_snapshot,
    format_system_snapshot,
    inspect_environment,
)
from air_suite.preferences import load_preferences, save_preferences
<<<<<<< HEAD
=======
from air_core.gui.appearance import select_appearance
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)


def _suite_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class SuiteLauncher:
    """Compact launcher with environment and hardware diagnostics."""

    def __init__(self, root: Any) -> None:
        import tkinter as tk
        from tkinter import messagebox, scrolledtext, ttk

        from PIL import Image, ImageTk

        from air_core.gui.style import apply_ttk_theme
        from air_core.version import SUITE_VERSION
        from air_inference.config.defaults import default_configuration

        self.tk = tk
        self.ttk = ttk
        self.messagebox = messagebox
        self.scrolledtext = scrolledtext
        self.Image = Image
        self.ImageTk = ImageTk
        self.version = SUITE_VERSION
        self.root = root
        self.configuration = default_configuration()
<<<<<<< HEAD
        self.colors = self.configuration["colors"]
        self.preferences: Dict[str, Any] = load_preferences()
=======
        self.preferences: Dict[str, Any] = load_preferences()
        select_appearance(
            self.configuration, str(self.preferences["appearance_mode"])
        )
        self.colors = self.configuration["colors"]
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        self.executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="air-suite-launcher",
        )
        self.environment_future: Optional[Future] = None
        self.system_future: Optional[Future] = None
        self.system_refresh_after: Optional[str] = None
        self.photo: Any = None
        self.status_var = tk.StringVar(value="Ready")

        root.title(f"AIR Suite v{self.version}")
        root.geometry("1120x760")
        root.minsize(920, 650)
        apply_ttk_theme(root, self.configuration)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._configure_launcher_styles()
        self._build_interface()
        self._start_initial_checks()
        self._poll_background_tasks()

    def _configure_launcher_styles(self) -> None:
        style = self.ttk.Style(self.root)
        font = str(self.configuration["gui"]["font"])
        style.configure(
            "LauncherHeader.TLabel",
            background=self.colors["panel_alt"],
            foreground=self.colors["text"],
            font=(font, 18, "bold"),
        )
        style.configure(
            "LauncherSub.TLabel",
            background=self.colors["panel_alt"],
            foreground=self.colors["muted"],
            font=(font, 9),
        )
        style.configure(
            "LauncherStatus.TLabel",
            background=self.colors["background"],
            foreground=self.colors["muted"],
            font=(font, 8),
        )

    def _build_interface(self) -> None:
        container = self.ttk.Frame(self.root, padding=16)
        container.pack(fill="both", expand=True)
        container.rowconfigure(2, weight=1)
        container.columnconfigure(0, weight=1)

        self._build_header(container)
        self._build_component_cards(container)
        self._build_diagnostics(container)
        footer = self.ttk.Frame(container)
        footer.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        self.ttk.Label(
            footer,
            textvariable=self.status_var,
            style="LauncherStatus.TLabel",
        ).pack(side="left")
        self.ttk.Label(
            footer,
            text="Tobias Arlt · Helmholtz-Zentrum Berlin",
            style="LauncherStatus.TLabel",
        ).pack(side="right")

    def _build_header(self, parent: Any) -> None:
        header = self.ttk.Frame(parent, style="Header.TFrame", padding=12)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        header.columnconfigure(1, weight=1)
        icon_path = os.path.join(
            _suite_root(),
            "air_suite",
            "assets",
            "icon.png",
        )
        try:
            with self.Image.open(icon_path) as source:
                image = source.convert("RGBA")
                image.thumbnail((68, 68), self.Image.Resampling.LANCZOS)
                self.photo = self.ImageTk.PhotoImage(image)
            self.tk.Label(
                header,
                image=self.photo,
                background=self.colors["panel_alt"],
                borderwidth=0,
            ).grid(row=0, column=0, rowspan=2, padx=(0, 12))
        except Exception:
            pass

        self.ttk.Label(
            header,
            text=f"AIR Suite v{self.version}",
            style="LauncherHeader.TLabel",
        ).grid(row=0, column=1, sticky="sw")
        self.ttk.Label(
            header,
            text="Autonomous Image Restoration",
            style="LauncherSub.TLabel",
        ).grid(row=1, column=1, sticky="nw")

        buttons = self.ttk.Frame(header, style="Header.TFrame")
        buttons.grid(row=0, column=2, rowspan=2, sticky="e")
        self.ttk.Button(
            buttons,
            text="Preferences",
            command=self.open_preferences,
        ).pack(side="left", padx=(0, 6))
        self.ttk.Button(
            buttons,
            text="Help",
            command=self.open_help,
        ).pack(side="left", padx=(0, 6))
        self.ttk.Button(
            buttons,
            text="Refresh",
            command=self.refresh_all,
        ).pack(side="left")

    def _build_component_cards(self, parent: Any) -> None:
        cards = self.ttk.Frame(parent)
        cards.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        cards.columnconfigure(0, weight=1, uniform="components")
        cards.columnconfigure(1, weight=1, uniform="components")

        trainer = self.ttk.LabelFrame(
            cards,
            text=f"AIR Trainer v{self.version}",
            padding=14,
        )
        trainer.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.ttk.Label(
            trainer,
            text=(
                "Train, compare and validate restoration CNNs for denoising, "
                "motion-artifact correction and ring-artifact correction."
            ),
            wraplength=430,
            style="Card.TLabel",
        ).pack(anchor="w", pady=(0, 10))
        self.ttk.Button(
            trainer,
            text="Open AIR Trainer",
            style="Accent.TButton",
            command=lambda: self.launch_component("run_trainer.py"),
        ).pack(fill="x")

        inference = self.ttk.LabelFrame(
            cards,
            text="AIR Inference Studio & Batch Processor",
            padding=14,
        )
        inference.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.ttk.Label(
            inference,
            text=(
                "Rank trained checkpoints, preview restoration quality and "
                "process complete recursive TIFF datasets safely."
            ),
            wraplength=430,
            style="Card.TLabel",
        ).pack(anchor="w", pady=(0, 10))
        self.ttk.Button(
            inference,
            text="Open AIR Inference",
            style="Accent.TButton",
            command=lambda: self.launch_component("run_inference.py"),
        ).pack(fill="x")

    def _build_diagnostics(self, parent: Any) -> None:
        diagnostics = self.ttk.Frame(parent)
        diagnostics.grid(row=2, column=0, sticky="nsew")
        diagnostics.rowconfigure(0, weight=1)
        diagnostics.columnconfigure(0, weight=3, uniform="diagnostics")
        diagnostics.columnconfigure(1, weight=2, uniform="diagnostics")

        environment = self.ttk.LabelFrame(
            diagnostics,
            text="Environment status",
            padding=8,
        )
        environment.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 6),
        )
        environment.rowconfigure(1, weight=1)
        environment.columnconfigure(0, weight=1)
        self.ttk.Label(
            environment,
            text=(
                "Green = reference version, yellow = different version, "
                "red = missing."
            ),
            style="InfoName.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))
        columns = ("component", "required", "detected")
        self.environment_tree = self.ttk.Treeview(
            environment,
            columns=columns,
            show="headings",
            height=12,
        )
        self.environment_tree.heading("component", text="Component")
        self.environment_tree.heading("required", text="Required")
        self.environment_tree.heading("detected", text="Detected")
        self.environment_tree.column("component", width=150, anchor="w")
        self.environment_tree.column("required", width=135, anchor="w")
        self.environment_tree.column("detected", width=230, anchor="w")
        scrollbar = self.ttk.Scrollbar(
            environment,
            orient="vertical",
            command=self.environment_tree.yview,
        )
        self.environment_tree.configure(yscrollcommand=scrollbar.set)
        self.environment_tree.grid(row=1, column=0, sticky="nsew")
        scrollbar.grid(row=1, column=1, sticky="ns")
        self.environment_tree.tag_configure(
            STATUS_OK,
            foreground=self.colors["success"],
        )
        self.environment_tree.tag_configure(
            STATUS_WARNING,
            foreground=self.colors["warning"],
        )
        self.environment_tree.tag_configure(
            STATUS_MISSING,
            foreground=self.colors["danger"],
        )

        system = self.ttk.LabelFrame(
            diagnostics,
            text="System information",
            padding=8,
        )
        system.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        system.rowconfigure(0, weight=1)
        system.columnconfigure(0, weight=1)
        self.system_text = self.scrolledtext.ScrolledText(
            system,
            wrap="word",
            width=42,
            height=18,
            font=(self.configuration["gui"]["mono_font"], 9),
            background=self.colors["log_background"],
            foreground=self.colors["text"],
            insertbackground=self.colors["text"],
            borderwidth=0,
            relief="flat",
        )
        self.system_text.grid(row=0, column=0, sticky="nsew")
        self._set_system_text("Collecting system information …")

    def _start_initial_checks(self) -> None:
        if bool(self.preferences["check_environment_on_startup"]):
            self.refresh_environment()
        else:
            self._show_environment_not_checked()
        self.refresh_system_information()

    def refresh_all(self) -> None:
        self.refresh_environment()
        self.refresh_system_information()

    def refresh_environment(self) -> None:
        if self.environment_future and not self.environment_future.done():
            return
        self.status_var.set("Checking package and CUDA versions …")
        self.environment_future = self.executor.submit(inspect_environment)

    def refresh_system_information(self) -> None:
        if self.system_future and not self.system_future.done():
            return
        self.system_future = self.executor.submit(collect_system_snapshot)

    def _poll_background_tasks(self) -> None:
        if self.environment_future and self.environment_future.done():
            future = self.environment_future
            self.environment_future = None
            try:
                self._render_environment(future.result())
                self.status_var.set("Environment check complete.")
            except Exception as exc:
                self.status_var.set(f"Environment check failed: {exc}")

        if self.system_future and self.system_future.done():
            future = self.system_future
            self.system_future = None
            try:
                self._set_system_text(format_system_snapshot(future.result()))
            except Exception as exc:
                self._set_system_text(f"System information failed: {exc}")
            self._schedule_system_refresh()
        self.root.after(120, self._poll_background_tasks)

    def _schedule_system_refresh(self) -> None:
        if self.system_refresh_after is not None:
            try:
                self.root.after_cancel(self.system_refresh_after)
            except Exception:
                pass
            self.system_refresh_after = None
        if not bool(self.preferences["auto_refresh_system_information"]):
            return
        delay = int(float(self.preferences["refresh_interval_seconds"]) * 1000)
        self.system_refresh_after = self.root.after(
            max(1000, delay),
            self.refresh_system_information,
        )

    def _render_environment(self, rows: List[EnvironmentStatus]) -> None:
        for item in self.environment_tree.get_children():
            self.environment_tree.delete(item)
        for row in rows:
            detected = row.detected
            if row.note:
                detected = f"{detected} · {row.note}"
            self.environment_tree.insert(
                "",
                "end",
                values=(row.component, row.required, detected),
                tags=(row.status,),
            )

    def _show_environment_not_checked(self) -> None:
        for item in self.environment_tree.get_children():
            self.environment_tree.delete(item)
        self.environment_tree.insert(
            "",
            "end",
            values=(
                "Environment check",
                "enabled on demand",
                "Press Refresh to run the check.",
            ),
            tags=(STATUS_WARNING,),
        )

    def _set_system_text(self, text: str) -> None:
        self.system_text.configure(state="normal")
        self.system_text.delete("1.0", "end")
        self.system_text.insert("1.0", text)
        self.system_text.configure(state="disabled")

    def launch_component(self, script_name: str) -> None:
        script = os.path.join(_suite_root(), script_name)
        try:
            subprocess.Popen(
                [sys.executable, script],
                cwd=_suite_root(),
            )
        except OSError as exc:
            self.messagebox.showerror("AIR Suite", str(exc))
            return
        if not bool(self.preferences["keep_launcher_open"]):
            self.close()

    def open_help(self) -> None:
        page = Path(_suite_root()) / "docs" / "index.html"
        try:
            webbrowser.open_new_tab(page.resolve().as_uri())
        except Exception as exc:
            self.messagebox.showerror("AIR Suite Help", str(exc))

    def open_preferences(self) -> None:
        dialog = self.tk.Toplevel(self.root)
        dialog.title("AIR Suite Preferences")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.grab_set()
        frame = self.ttk.Frame(dialog, padding=14)
        frame.pack(fill="both", expand=True)

        check_environment = self.tk.BooleanVar(
            value=bool(self.preferences["check_environment_on_startup"])
        )
        auto_refresh = self.tk.BooleanVar(
            value=bool(self.preferences["auto_refresh_system_information"])
        )
        keep_open = self.tk.BooleanVar(
            value=bool(self.preferences["keep_launcher_open"])
        )
        interval = self.tk.StringVar(
            value=str(self.preferences["refresh_interval_seconds"])
        )
<<<<<<< HEAD
=======
        appearance = self.tk.StringVar(
            value=str(self.preferences["appearance_mode"])
        )
        self.ttk.Label(
            frame, text="Colors", style="InfoValue.TLabel"
        ).grid(row=0, column=0, sticky="w", pady=(0, 5))
        self.ttk.Label(frame, text="Appearance mode").grid(
            row=1, column=0, sticky="w", padx=(24, 8), pady=3
        )
        self.ttk.Combobox(
            frame, textvariable=appearance, state="readonly",
            values=("system", "dark", "bright"), width=12,
        ).grid(row=1, column=1, sticky="w", pady=3)
        self.ttk.Label(
            frame, text="General", style="InfoValue.TLabel"
        ).grid(row=2, column=0, sticky="w", pady=(10, 4))
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)

        self.ttk.Checkbutton(
            frame,
            text="Check package and CUDA versions at launcher startup",
            variable=check_environment,
<<<<<<< HEAD
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=3)
=======
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=3)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        self.ttk.Checkbutton(
            frame,
            text="Refresh system information automatically",
            variable=auto_refresh,
<<<<<<< HEAD
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=3)
        self.ttk.Label(frame, text="Refresh interval [s]").grid(
            row=2,
=======
        ).grid(row=4, column=0, columnspan=2, sticky="w", pady=3)
        self.ttk.Label(frame, text="Refresh interval [s]").grid(
            row=5,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            column=0,
            sticky="w",
            padx=(24, 8),
            pady=3,
        )
        self.ttk.Spinbox(
            frame,
            from_=1,
            to=300,
            increment=1,
            width=10,
            textvariable=interval,
<<<<<<< HEAD
        ).grid(row=2, column=1, sticky="w", pady=3)
=======
        ).grid(row=5, column=1, sticky="w", pady=3)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        self.ttk.Checkbutton(
            frame,
            text="Keep launcher open after starting a component",
            variable=keep_open,
<<<<<<< HEAD
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=3)
=======
        ).grid(row=6, column=0, columnspan=2, sticky="w", pady=3)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)

        path_label = self.ttk.Label(
            frame,
            text=(
                "Preferences are stored in the user profile under "
                ".air_suite/launcher_preferences.json."
            ),
            wraplength=480,
            style="InfoName.TLabel",
        )
        path_label.grid(
<<<<<<< HEAD
            row=4,
=======
            row=7,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            column=0,
            columnspan=2,
            sticky="w",
            pady=(10, 12),
        )
        buttons = self.ttk.Frame(frame)
<<<<<<< HEAD
        buttons.grid(row=5, column=0, columnspan=2, sticky="e")
=======
        buttons.grid(row=8, column=0, columnspan=2, sticky="e")
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        self.ttk.Button(
            buttons,
            text="Cancel",
            command=dialog.destroy,
        ).pack(side="right", padx=(6, 0))
        self.ttk.Button(
            buttons,
            text="Save",
            style="Accent.TButton",
            command=lambda: self._save_preferences_dialog(
                dialog,
                check_environment,
                auto_refresh,
                interval,
                keep_open,
<<<<<<< HEAD
=======
                appearance,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            ),
        ).pack(side="right")

    def _save_preferences_dialog(
        self,
        dialog: Any,
        check_environment: Any,
        auto_refresh: Any,
        interval: Any,
        keep_open: Any,
<<<<<<< HEAD
=======
        appearance: Any,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    ) -> None:
        try:
            refresh_interval = float(interval.get())
        except (TypeError, ValueError):
            self.messagebox.showerror(
                "AIR Suite Preferences",
                "Refresh interval must be a number between 1 and 300 seconds.",
                parent=dialog,
            )
            return
        if not 1.0 <= refresh_interval <= 300.0:
            self.messagebox.showerror(
                "AIR Suite Preferences",
                "Refresh interval must be between 1 and 300 seconds.",
                parent=dialog,
            )
            return
        self.preferences = {
            "check_environment_on_startup": bool(check_environment.get()),
            "auto_refresh_system_information": bool(auto_refresh.get()),
            "refresh_interval_seconds": refresh_interval,
            "keep_launcher_open": bool(keep_open.get()),
<<<<<<< HEAD
=======
            "appearance_mode": str(appearance.get()),
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        }
        try:
            path = save_preferences(self.preferences)
        except OSError as exc:
            self.messagebox.showerror(
                "AIR Suite Preferences",
                str(exc),
                parent=dialog,
            )
            return
<<<<<<< HEAD
=======
        select_appearance(
            self.configuration, str(self.preferences["appearance_mode"])
        )
        self.colors = self.configuration["colors"]
        from air_core.gui.style import apply_ttk_theme
        apply_ttk_theme(self.root, self.configuration)
        self._configure_launcher_styles()
        self.system_text.configure(
            background=self.colors["log_background"],
            foreground=self.colors["text"],
            insertbackground=self.colors["text"],
        )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        self.status_var.set(f"Preferences saved: {path}")
        dialog.destroy()
        self._schedule_system_refresh()

    def close(self) -> None:
        if self.system_refresh_after is not None:
            try:
                self.root.after_cancel(self.system_refresh_after)
            except Exception:
                pass
        self.executor.shutdown(wait=False, cancel_futures=True)
        try:
            self.root.destroy()
        except Exception:
            pass


def main() -> None:
    """Start the AIR Suite launcher."""
    import tkinter as tk

    root = tk.Tk()
    SuiteLauncher(root)
    root.mainloop()
