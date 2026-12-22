"""The ``neuroscope-studio`` command."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from neuroscope.studio import theme

OPTIONS = {
    "browser.gatherUsageStats": "false",
    "client.toolbarMode": "minimal",
    "server.maxUploadSize": "70",  # Core reads model files up to 68 MiB.
    "server.address": "localhost",
    "theme.base": "dark",
    "theme.primaryColor": theme.BLUE,
    "theme.backgroundColor": theme.BACKGROUND,
    "theme.secondaryBackgroundColor": theme.SURFACE,
    "theme.textColor": theme.TEXT,
}


def command(extra: list[str]) -> list[str]:
    """Build the Streamlit command. Later options override earlier ones."""
    app = Path(__file__).with_name("app.py")
    options = [f"--{name}={value}" for name, value in OPTIONS.items()]
    return [sys.executable, "-m", "streamlit", "run", str(app), *options, *extra]


def main() -> None:
    """Start Studio, passing extra arguments on to Streamlit."""
    try:
        raise SystemExit(subprocess.call(command(sys.argv[1:])))
    except KeyboardInterrupt:
        raise SystemExit(0) from None
