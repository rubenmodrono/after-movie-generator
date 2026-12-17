import json
import shutil
import subprocess
from pathlib import Path
import yaml

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def probe_video(file_path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return {"file": file_path.name, "error": res.stderr.strip()}

    data = json.loads(res.stdout)
    vstream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not vstream:
        return {"file": file_path.name, "error": "No video stream"}

    num, den = vstream.get("r_frame_rate", "0/1").split("/")
    fps = round(float(num) / float(den), 2) if float(den) else 0.0
    width = int(vstream.get("width", 0))
    height = int(vstream.get("height", 0))
    duration = round(float(data.get("format", {}).get("duration", 0.0)), 2)

    return {
        "file": file_path.name,
        "codec": vstream.get("codec_name", "unknown"),
        "width": width,
        "height": height,
        "orientation": "vertical" if height >= width else "horizontal",
        "fps": fps,
        "duration_s": duration,
        "bitrate_kbps": round(int(data.get("format", {}).get("bit_rate", 0)) / 1000, 1),
    }


def run_audit(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["raw_videos_dir"])
    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_ok = shutil.which("ffmpeg") is not None
    ffprobe_ok = shutil.which("ffprobe") is not None

    if not ffprobe_ok:
        raise RuntimeError("ffprobe no encontrado en PATH. Instala FFmpeg en Windows.")

    videos = sorted([p for p in raw_dir.glob("*") if p.suffix.lower() in VIDEO_EXTS])
    records = [probe_video(v) for v in videos]

    report_lines = [
        "# Audit Report - Aftermovie Generator",
        "",
        f"- **FFmpeg disponible:** {'OK' if ffmpeg_ok else 'NO'}",
        f"- **FFprobe disponible:** {'OK' if ffprobe_ok else 'NO'}",
        f"- **Videos detectados en `{raw_dir}`:** {len(videos)}",
        "",
        "| Archivo | Tag | Resolución | Orientación | FPS | Duración (s) | Codec |",
        "|---|---|---|---|---|---|---|",
    ]

    intro_p = cfg["narrative_rules"]["intro_prefix"]
    must_p = cfg["narrative_rules"]["must_include_prefix"]

    for r in records:
        if "error" in r:
            report_lines.append(f"| {r['file']} | ERROR | - | - | - | - | {r['error']} |")
            continue
        tag = "INTRO" if r["file"].startswith(intro_p) else ("MUST" if r["file"].startswith(must_p) else "HIGHLIGHT")
        report_lines.append(
            f"| {r['file']} | {tag} | {r['width']}x{r['height']} | {r['orientation']} | {r['fps']} | {r['duration_s']} | {r['codec']} |"
        )

    final_draft = out_dir / "preview_draft.mp4"
    if final_draft.exists():
        p = probe_video(final_draft)
        report_lines += [
            "",
            "## Render Draft",
            f"- **Archivo:** `{final_draft}`",
            f"- **Resolución:** {p.get('width')}x{p.get('height')} | **FPS:** {p.get('fps')} | **Duración:** {p.get('duration_s')}s | **Bitrate:** {p.get('bitrate_kbps')} kbps",
        ]

    report_path = out_dir / "audit_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"[AUDIT] Informe guardado en {report_path}")


if __name__ == "__main__":
    run_audit()
