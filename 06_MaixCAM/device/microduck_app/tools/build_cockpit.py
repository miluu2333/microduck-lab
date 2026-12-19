from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import base64, json

root = Path(__file__).resolve().parents[1]
version = "0.5.8"
assets = sorted((root / "cockpit").glob("*.png"))
images = {
    p.stem: "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()
    for p in assets
}
(root / "review" / "触屏预览.html").write_text(
    (root / "tools" / "preview.template.html")
    .read_text("utf-8-sig")
    .replace("ARTWORK", json.dumps(images)),
    encoding="utf8",
)
files = [
    "app.yaml",
    "main.py",
    "diagnostics.py",
    "icon.png",
    "maixcam_minimal.py",
    "maixcam_native_bench.py",
    "velstand.onnx",
    "velstand.npz",
    "libvelstand.so",
    "cockpit_app.py",
    "cockpit_ports.py",
    "voice_kws.py",
    "track_vision.py",
    "mode_lan.py",
    "remote.html",
    "live_modes.py",
    "lap_track.py",
    "gait_input.py",
    "head_tracking.py",
    "red_offset.cpp",
] + [
    p.relative_to(root).as_posix()
    for p in sorted((root / "core").glob("*.py")) + assets
]
(root / "app.yaml").write_text(
    f"id: microduck\nname: Micro Duck\nversion: {version}\nauthor: Micro Duck\nicon: icon.png\ndesc: Phone Wi-Fi remote, PC VLA, onboard vision, voice and line following\nfiles:\n"
    + "".join(f"  - {f}\n" for f in files),
    encoding="utf8",
)
with ZipFile(root / f"dist/microduck_v{version}.zip", "w", ZIP_DEFLATED) as z:
    for f in files:
        z.write(root / f, "microduck/" + f)
