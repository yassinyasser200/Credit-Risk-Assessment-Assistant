"""Render docs/architecture.svg to docs/architecture.png and docs/architecture.pdf.

Uses a locally installed Chromium browser (Microsoft Edge or Google Chrome) in headless mode,
so no extra Python package is needed.

    python scripts/render_architecture.py
    python scripts/render_architecture.py --browser "C:/path/to/chrome.exe"
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SVG = DOCS / "architecture.svg"
WIDTH, HEIGHT = 1600, 960

CANDIDATES = [  # Chrome first: headless Edge sometimes exits early while Edge is already open
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]


def find_browser(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for name in ("chrome", "google-chrome", "chromium", "chromium-browser", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    for path in CANDIDATES:
        if os.path.exists(path):
            return path
    sys.exit("No Edge/Chrome/Chromium found. Pass --browser <path>.")


def page_html(svg_text: str) -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        f"@page {{ size: {WIDTH}px {HEIGHT}px; margin: 0; }}"
        "html,body{margin:0;padding:0;background:#fff}svg{display:block}"
        f"</style></head><body>{svg_text}</body></html>"
    )


def render(browser: str) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # browser may hold its lockfile briefly
        html = Path(tmp) / "architecture.html"
        html.write_text(page_html(SVG.read_text(encoding="utf-8")), encoding="utf-8")
        url = html.as_uri()
        def run(profile, *args):
            # A separate profile per call: the previous headless browser may still hold its lock.
            subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                            f"--user-data-dir={Path(tmp) / profile}", *args, url],
                           check=True, capture_output=True, timeout=120)

        for name in ("architecture.png", "architecture.pdf"):
            (DOCS / name).unlink(missing_ok=True)
        run("png", "--force-device-scale-factor=1.5", f"--window-size={WIDTH},{HEIGHT}",
            f"--screenshot={DOCS / 'architecture.png'}")
        run("pdf", "--no-pdf-header-footer", f"--print-to-pdf={DOCS / 'architecture.pdf'}")
    for name in ("architecture.png", "architecture.pdf"):
        path = DOCS / name
        if not path.exists():
            sys.exit(f"{name} was not written; try --browser with another Chromium browser.")
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--browser", help="path to msedge/chrome/chromium")
    render(find_browser(parser.parse_args().browser))
