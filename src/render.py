from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
from pathlib import Path
import yaml
from typography import generate_ass


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_audio_path(cfg: dict) -> Path:
    configured = Path(cfg["paths"]["audio_file"])
    if configured.exists():
        return configured
    candidates = sorted(configured.parent.glob("*.mp3"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No se encontró pista de audio en {configured}")


def probe_duration(file_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        try:
            return float(res.stdout.strip())
        except ValueError:
            pass
    return 0.0


def build_encode_args(codec: str, crf: int, preset_x264: str) -> list[str]:
    if codec == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
    return ["-c:v", codec, "-preset", preset_x264, "-crf", str(crf)]


def run_render(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    work_dir = Path(cfg["paths"]["work_dir"])
    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    is_final = cfg["project"]["mode"] == "final"
    w, h = cfg["video"]["final_resolution"] if is_final else cfg["video"]["draft_resolution"]
    fps = int(cfg["video"]["fps"])
    crf = int(cfg["video"]["crf_final"] if is_final else cfg["video"]["crf_draft"])
    codec = cfg["video"].get("codec_final" if is_final else "codec_draft", "libx264")

    meta = json.loads((work_dir / "scenes_meta.json").read_text(encoding="utf-8"))
    norm_dir = work_dir / "clips_norm"
    norm_dir.mkdir(parents=True, exist_ok=True)
    for old_mp4 in norm_dir.glob("*.mp4"):
        old_mp4.unlink()

    cg = cfg["video"]["color_grade"]
    eq_filter = (
        f",eq=contrast={cg['contrast']}:saturation={cg['saturation']}:brightness={cg['brightness']}"
        if cg["enabled"] else ""
    )
    vf_norm = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},fps={fps},format=yuv420p{eq_filter}"
    )

    def _norm_item(item):
        src = Path(item.get("upscaled_file") or item.get("slowmo_file") or item["trimmed_file"])
        dst = norm_dir / src.name
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src),
            "-vf", vf_norm,
            *build_encode_args(codec, crf, "veryfast"),
            "-an",
            str(dst),
        ]
        subprocess.run(cmd, check=True)
        clip_dur = probe_duration(dst)
        if clip_dur <= 0:
            item_factor = float(item.get("slowmo_factor", 1.0))
            clip_dur = float(item["trim_duration"]) / item_factor
        return f"file '{dst.resolve().as_posix()}'", clip_dur

    workers = 2 if codec == "h264_nvenc" else min(4, os.cpu_count() or 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_norm_item, meta))

    concat_lines = [r[0] for r in results]
    total_dur = sum(r[1] for r in results)

    concat_file = work_dir / "concat.txt"
    concat_file.write_text("\n".join(concat_lines), encoding="utf-8")

    out_name = "aftermovie_4k_final.mp4" if is_final else "preview_draft.mp4"
    out_path = out_dir / out_name

    audio_path = resolve_audio_path(cfg)
    fade_out = float(cfg.get("audio", {}).get("fade_out_sec", 2.5))
    fade_start = max(0.0, total_dur - fade_out)
    af_filter = f"atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,afade=t=out:st={fade_start:.3f}:d={fade_out:.3f}"

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-stream_loop", "-1", "-i", str(audio_path),
    ]

    if cfg["typography"]["enabled"]:
        ass_path = generate_ass(config_path, total_duration=total_dur)
        fonts_dir = Path("assets/fonts")
        has_custom_fonts = fonts_dir.exists() and any(
            p.suffix.lower() in {".ttf", ".otf"} for p in fonts_dir.iterdir()
        )
        ass_filter = f"ass={ass_path.as_posix()}"
        if has_custom_fonts:
            ass_filter += f":fontsdir={fonts_dir.as_posix()}"
        cmd += ["-vf", ass_filter]

    cmd += [
        "-af", af_filter,
        "-map", "0:v:0",
        "-map", "1:a:0",
        *build_encode_args(codec, crf, "fast"),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(out_path),
    ]

    subprocess.run(cmd, check=True)
    print(f"[RENDER] Video generado en {out_path} (duración estimada: {total_dur:.2f}s)")


if __name__ == "__main__":
    run_render()
