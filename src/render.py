import json
import subprocess
from pathlib import Path
import yaml
from typography import generate_ass


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_render(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    work_dir = Path(cfg["paths"]["work_dir"])
    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    is_final = cfg["project"]["mode"] == "final"
    w, h = cfg["video"]["final_resolution"] if is_final else cfg["video"]["draft_resolution"]
    fps = int(cfg["video"]["fps"])
    crf = int(cfg["video"]["crf_final"] if is_final else cfg["video"]["crf_draft"])

    meta = json.loads((work_dir / "scenes_meta.json").read_text(encoding="utf-8"))
    norm_dir = work_dir / "clips_norm"
    norm_dir.mkdir(parents=True, exist_ok=True)

    cg = cfg["video"]["color_grade"]
    eq_filter = (
        f",eq=contrast={cg['contrast']}:saturation={cg['saturation']}:brightness={cg['brightness']}"
        if cg["enabled"] else ""
    )
    vf_norm = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},fps={fps},format=yuv420p{eq_filter}"
    )

    concat_lines = []
    total_dur = 0.0
    factor = float(cfg["slowmo"]["factor"]) if cfg["slowmo"]["enabled"] else 1.0

    for item in meta:
        src = Path(item.get("slowmo_file") or item["trimmed_file"])
        dst = norm_dir / src.name
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src),
            "-vf", vf_norm,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
            "-an",
            str(dst),
        ]
        subprocess.run(cmd, check=True)
        concat_lines.append(f"file '{dst.resolve().as_posix()}'")
        total_dur += float(item["trim_duration"]) / factor

    concat_file = work_dir / "concat.txt"
    concat_file.write_text("\n".join(concat_lines), encoding="utf-8")

    out_name = "aftermovie_4k_final.mp4" if is_final else "preview_draft.mp4"
    out_path = out_dir / out_name

    if cfg["typography"]["enabled"]:
        ass_path = generate_ass(config_path, total_duration=total_dur)
        ass_escaped = str(ass_path.resolve().as_posix()).replace(":", r"\:")
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-vf", f"ass='{ass_escaped}'",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            "-movflags", "+faststart",
            str(out_path),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-c", "copy",
            str(out_path),
        ]

    subprocess.run(cmd, check=True)
    print(f"[RENDER] Video generado en {out_path}")


if __name__ == "__main__":
    run_render()
