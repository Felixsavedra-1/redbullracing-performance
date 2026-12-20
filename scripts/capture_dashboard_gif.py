"""
Capture a cinematic widescreen GIF of the dashboard.
Usage: python scripts/capture_dashboard_gif.py
Output: docs/dashboard.gif

The GIF opens on the all-seasons view, switches the season filter to one year, then
scrolls the page through a 2.39:1 anamorphic letterbox slot (a short, wide viewport)
for a cinemascope feel. Frames are captured at 2x device scale for crisp text, then
encoded with gifski. Requires gifski on PATH.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).parent))
from logging_utils import setup_logging

_log = setup_logging()

REPO = Path(__file__).parent.parent
HTML_PATH = REPO / "data" / "exports" / "dashboard.html"
OUT_PATH = REPO / "docs" / "dashboard.gif"

# Short, wide viewport (~2.39:1) renders the desktop layout through an
# anamorphic letterbox slot; captured at 2x for crisp downscaling.
VIEWPORT_W = 1500
VIEWPORT_H = 628
DEVICE_SCALE = 2

TARGET_FRAMES = 84
HOLD_FRAMES = 16
SWITCH_FRAMES = 26
SHOWCASE_SEASON = "2023"
RAMP_FRAC = 0.18
FRAME_MS = 60
TARGET_W = 1200


def build_scroll_sequence(frames=TARGET_FRAMES):
    ramp = max(int(frames * RAMP_FRAC), 1)

    vel = []
    for i in range(frames):
        if i < ramp:
            v = (i + 1) / ramp
        elif i >= frames - ramp:
            v = (frames - i) / ramp
        else:
            v = 1.0
        vel.append(v)

    cum, s = [], 0.0
    for v in vel:
        s += v
        cum.append(s)
    return [c / cum[-1] for c in cum]


def encode_gif(frame_dir: Path, out_path: Path = OUT_PATH, frame_ms: int = FRAME_MS,
               width: int = TARGET_W, quality: int = 90):
    """gifski picks per-frame palettes with temporal dithering: far smaller than an
    ffmpeg palettegen encode at the same quality."""
    frames = sorted(str(f) for f in frame_dir.glob("f*.png"))
    subprocess.run(
        ["gifski", "--fps", f"{1000 / frame_ms:g}", "--width", str(width),
         "--quality", str(quality), "-o", str(out_path), *frames],
        check=True, capture_output=True,
    )


def require_tools():
    if not HTML_PATH.exists():
        _log.error("%s not found. Run: python scripts/run_analysis.py --export", HTML_PATH)
        sys.exit(1)
    if shutil.which("gifski") is None:
        _log.error("gifski not found on PATH. Install it (e.g. `brew install gifski`).")
        sys.exit(1)


def main():
    require_tools()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    url = HTML_PATH.as_uri()

    _log.info("Launching browser → %s", url)

    with tempfile.TemporaryDirectory(prefix="dashgif_") as tmp:
        frame_dir = Path(tmp)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(
                viewport={"width": VIEWPORT_W, "height": VIEWPORT_H},
                device_scale_factor=DEVICE_SCALE,
            )

            page.goto(url, wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(2500)

            page_h = page.evaluate("document.documentElement.scrollHeight")
            max_scroll = max(page_h - VIEWPORT_H, 1)
            _log.info("Page height: %dpx  max_scroll: %dpx", page_h, max_scroll)

            def shoot(idx):
                page.screenshot(path=str(frame_dir / f"f{idx:04d}.png"), type="png")

            # Open on the all-seasons view, then switch the season filter so the KPIs
            # and charts visibly re-render before the scroll-through.
            idx = 0
            for _ in range(HOLD_FRAMES):
                page.wait_for_timeout(FRAME_MS)
                shoot(idx)
                idx += 1
            page.select_option("#season", SHOWCASE_SEASON)
            for _ in range(SWITCH_FRAMES):
                page.wait_for_timeout(FRAME_MS)
                shoot(idx)
                idx += 1

            for frac in build_scroll_sequence():
                page.evaluate(f"window.scrollTo(0, {int(frac * max_scroll)})")
                page.wait_for_timeout(18)
                shoot(idx)
                idx += 1
            total = idx
            _log.info("Captured %d frames", total)

            browser.close()

        _log.info("Encoding GIF (gifski, %dms/frame, %dpx wide) → %s", FRAME_MS, TARGET_W, OUT_PATH)
        encode_gif(frame_dir)

    size_mb = OUT_PATH.stat().st_size / 1_048_576
    _log.info("Done. %d frames · %.1f MB → %s", total, size_mb, OUT_PATH)


if __name__ == "__main__":
    main()
