"""Shared dark, bright and operating-system theme selection.

The historical dark palette remains unchanged. Both modes work on Tkinter's
portable ``clam`` theme. No additional GUI dependencies are required.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, Mapping, Optional

DARK_COLORS = {'background': '#0b111a',
 'panel': '#121b28',
 'panel_alt': '#172334',
 'input': '#0f1722',
 'text': '#e8eef7',
 'muted': '#8fa0b5',
 'border': '#26374d',
 'moonlight': '#0b4070',
 'moonlight_active': '#9bc7ec',
 'accent': '#3b82f6',
 'success': '#22c55e',
 'warning': '#f59e0b',
 'danger': '#ef4444',
 'log_background': '#09101a',
 'graph_background': '#0c1521',
 'gpu_curve': '#38bdf8',
 'vram_curve': '#a78bfa',
 'cpu_curve': '#34d399',
 'ram_curve': '#fbbf24',
 'progress_scanner': '#c4361d',
 'progress_core': '#fa5b3e',
 'hyperparameter_curve': '#60a5fa'}

BRIGHT_COLORS = {'background': '#fcfdfe',
 'panel': '#ffffff',
 'panel_alt': '#e8f0fa',
 'input': '#ffffff',
 'text': '#1b2b41',
 'muted': '#52667c',
 'border': '#cedeed',
 'moonlight': '#cedeed',
 'moonlight_active': '#cedeed',
 'accent': '#4585cf',
 'success': '#137547',
 'warning': '#9b5a06',
 'danger': '#d44926',
 'log_background': '#f8fbfe',
 'graph_background': '#ffffff',
 'gpu_curve': '#0569a3',
 'vram_curve': '#7648ac',
 'cpu_curve': '#148251',
 'ram_curve': '#a26300',
 'progress_scanner': '#aa351b',
 'progress_core': '#d44926',
 'hyperparameter_curve': '#1263ab'}

MODES = ("system", "dark", "bright")


def system_color_mode() -> str:
    """Determine the OS application-color preference, or default to dark."""
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            ) as registry:
                value, _ = winreg.QueryValueEx(registry, "AppsUseLightTheme")
            return "bright" if int(value) else "dark"
        except (OSError, ValueError, ImportError):
            return "dark"
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["defaults", "read", "-g", "AppleInterfaceStyle"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            return "dark" if result.returncode == 0 else "bright"
        except (OSError, subprocess.TimeoutExpired):
            return "bright"
    theme = os.environ.get("GTK_THEME", "").lower()
    if theme:
        return "dark" if "dark" in theme else "bright"
    try:
        result = subprocess.run(
            ["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if result.returncode == 0:
            value = result.stdout.strip().lower()
            if "prefer-dark" in value:
                return "dark"
            if "prefer-light" in value or "default" in value:
                return "bright"
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "dark"


def resolved_mode(configuration: Mapping[str, Any]) -> str:
    """Resolve the configured mode without modifying the config."""
    value = str(configuration.get("appearance", {}).get("mode", "system"))
    if value == "system":
        return system_color_mode()
    return value if value in MODES else "dark"


def apply_appearance(
    configuration: Dict[str, Any],
    legacy_colors: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Restore the palette selected for this machine and migrate old files."""
    theme = configuration.setdefault("appearance", {})
    if theme.get("mode") not in MODES:
        theme["mode"] = "system"
    dark = dict(DARK_COLORS)
    bright = dict(BRIGHT_COLORS)
    dark.update(theme.get("dark_colors", {}))
    bright.update(theme.get("bright_colors", {}))
    if legacy_colors is not None:
        dark.update({key: value for key, value in legacy_colors.items()
                     if key in dark and isinstance(value, str)})
    theme["dark_colors"] = dark
    theme["bright_colors"] = bright
    configuration["colors"] = copy.deepcopy(
        theme["bright_colors"] if resolved_mode(configuration) == "bright"
        else theme["dark_colors"]
    )
    return configuration


def remember_active_colors(configuration: Dict[str, Any]) -> None:
    """Keep user-edited colors when changing to another appearance mode."""
    appearance = configuration["appearance"]
    key = "bright_colors" if resolved_mode(configuration) == "bright" else "dark_colors"
    palette = dict(appearance[key])
    palette.update({key: value for key, value in configuration["colors"].items()
                    if key in palette and isinstance(value, str)})
    appearance[key] = palette


def select_appearance(configuration: Dict[str, Any], mode: str) -> None:
    """Save active custom colors, switch mode and restore its palette."""
    if mode not in MODES:
        raise ValueError("Appearance must be system, dark or bright")
    if "appearance" not in configuration:
        apply_appearance(configuration)
    remember_active_colors(configuration)
    configuration["appearance"]["mode"] = mode
    apply_appearance(configuration)


def refresh_system_appearance(configuration: Dict[str, Any]) -> bool:
    """Update an open window when the OS appearance preference changes."""
    if configuration.get("appearance", {}).get("mode") != "system":
        return False
    new_colors = configuration["appearance"][
        "bright_colors" if system_color_mode() == "bright" else "dark_colors"
    ]
    if configuration.get("colors") == new_colors:
        return False
    configuration["colors"] = copy.deepcopy(new_colors)
    return True


def launcher_appearance_mode() -> Optional[str]:
    """Return the launcher-selected palette, if a preference was saved.

    AIR_SUITE_THEME is useful for child processes started by the launcher.
    Direct starts use the same user preference file, without writing into it.
    """
    environment_mode = os.environ.get("AIR_SUITE_THEME", "").lower()
    if environment_mode in MODES:
        return environment_mode
    custom_path = os.environ.get("AIR_SUITE_PREFERENCES", "").strip()
    preference_file = (
        Path(custom_path).expanduser()
        if custom_path else Path.home() / ".air_suite" / "launcher_preferences.json"
    )
    try:
        content = json.loads(preference_file.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(content, dict):
        return None
    selection = content.get("appearance_mode")
    return selection if selection in MODES else None


def apply_launcher_appearance(configuration: Dict[str, Any]) -> bool:
    """Use the shared launcher theme for GUI startup, preserving palettes."""
    selected = launcher_appearance_mode()
    if selected is None:
        return False
    configuration.setdefault("appearance", {})["mode"] = selected
    apply_appearance(configuration)
    return True
