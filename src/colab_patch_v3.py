import argparse
import shutil
import subprocess
from pathlib import Path

import torch
import yaml

from colab_enhance import (
    detect_gpu_encoder,
    load_rife_model,
    probe_video_info,
    run_rife_clip,
)
from colab_patch_intro_outro import (
    build_encode_args,
    load_config,
    probe_keyframes,
    probe_timescale,
    resolve_audio_path,
)


def write_bordered_ass(
    out_ass: Path,
    w: int,
    h: int,
    font_name: str,
    fsize: int,
    sub_size: int,
    outline: int,
    title: str,
    subtitle: str,
    start_s: float,
    end_s: float,
    fad_in_ms: int,
    fad_out_ms: int,
):
    def fmt_time(sec: float) -> str:
        hrs = int(sec // 3600)
        mins = int((sec % 3600) // 60)
        s = sec % 60
        return f"{hrs}:{mins:02d}:{s:05.2f}"

    text = f"{{\\fad({fad_in_ms},{fad_out_ms})}}{title}"
    if subtitle:
        text += f"\\N{{\\fs{sub_size}\\b0\\i1\\c&H00EAEAEA&}}{subtitle}"

    ass = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Center,{font_name},{fsize},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,2,0,1,{outline},3,5,60,60,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,{fmt_time(start_s)},{fmt_time(end_s)},Center,,0,0,0,,{text}
"""
    out_ass.write_text(ass, encoding="utf-8")


def extract_reencode(src: Path, start_s: float, end_s: float, dst: Path, fps: int, enc_args: list[str]):
    dur = max(0.05, end_s - start_s)
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.6f}", "-t", f"{dur:.6f}",
        "-i", str(src),
        "-vf", f"fps={fps},format=yuv420p",
        *enc_args, "-an", str(dst),
    ], check=True)


def extract_copy(src: Path, start_s: float, end_s: float, dst: Path):
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.6f}", "-to", f"{end_s:.6f}",
        "-i", str(src),
        "-c:v", "copy", "-an", str(dst),
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description="Parche v3: corte 20-31s, textos grandes con reborde negro, fundidos largos y slow-mo en 3:41-3:47 + final")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--v2-video", default="output/aftermovie_4k_final_v2.mp4")
    parser.add_argument("--rife-dir", default="/content/Practical-RIFE")
    parser.add_argument("--rife-model", default="/content/Practical-RIFE/train_log")
    parser.add_argument("--out-file", default="output/aftermovie_4k_final_v3.mp4")
    parser.add_argument("--drive-out-dir", default="/content/drive/MyDrive/Aftermovie_Output")
    args = parser.parse_args()

    cfg = load_config(args.config)
    work_dir = Path(cfg["paths"]["work_dir"])
    v3_dir = work_dir / "v3_parts"
    v3_dir.mkdir(parents=True, exist_ok=True)

    v2_path = Path(args.v2_video)
    if not v2_path.exists():
        drive_v2 = Path(args.drive_out_dir) / v2_path.name
        assert drive_v2.exists(), f"No se encontró {v2_path} ni {drive_v2}"
        v2_path = drive_v2

    norm_dir = work_dir / "clips_norm"
    existing_norm = sorted(norm_dir.glob("*.mp4"))
    assert len(existing_norm) >= 3, f"Se necesitan clips limpios 01, 02 y 42 en {norm_dir}"

    w, h = cfg["video"]["final_resolution"]
    fps = int(cfg["video"]["fps"])
    crf = int(cfg["video"]["crf_final"])
    timescale = probe_timescale(v2_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_enc = detect_gpu_encoder()
    codec = "h264_nvenc" if "h264_nvenc" in gpu_enc else "libx264"
    enc_args = build_encode_args(codec, crf, timescale)

    _, _, _, v2_dur = probe_video_info(v2_path)
    kfs = probe_keyframes(v2_path)
    print(f"[V3] Video base: {v2_path} ({v2_dur:.2f}s) | codec={codec} | timescale={timescale}", flush=True)

    # Duraciones exactas de 01+02 y 42 en v2
    intro_dur = sum(probe_video_info(p)[3] for p in existing_norm[:2])
    must_src = existing_norm[-1]
    _, _, _, must_v2_dur = probe_video_info(must_src)
    must_start_v2 = v2_dur - must_v2_dur

    # --- 1. Intro limpio (01+02) con fundido desde negro largo (3.5s) y texto grande fijo con reborde negro ---
    print("[V3] 1/5 Intro: fundido desde negro 3.5s + texto grande fijo con reborde negro...", flush=True)
    intro_concat = work_dir / "v3_intro_concat.txt"
    intro_concat.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in existing_norm[:2]), encoding="utf-8")

    font_name = cfg["typography"].get("font_name", "Georgia")
    intro_ass = work_dir / "v3_intro.ass"
    write_bordered_ass(
        intro_ass, w, h, font_name, 124, 88, 6,
        cfg["typography"]["intro_title"],
        cfg["typography"]["intro_subtitle"],
        start_s=0.0,
        end_s=min(9.0, max(6.5, intro_dur - 1.2)),
        fad_in_ms=0,
        fad_out_ms=700,
    )
    seg_01_intro = v3_dir / "01_intro.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(intro_concat),
        "-vf", f"fade=t=in:st=0:d=3.5,ass={intro_ass.as_posix()},fps={fps},format=yuv420p",
        *enc_args, "-an", str(seg_01_intro),
    ], check=True)

    # --- 2. Corte [20.0s .. 31.0s] eliminado + copia del bloque central hasta 3:41 (221s) ---
    print("[V3] 2/5 Eliminando tramo 20s-31s y copiando bloque central hasta 3:41...", flush=True)
    seg_02_pre20 = v3_dir / "02_pre20.mp4"
    extract_reencode(v2_path, intro_dur, 20.0, seg_02_pre20, fps, enc_args)

    k1 = next((k for k in kfs if k >= 31.5), 34.0)
    seg_03_post31 = v3_dir / "03_post31.mp4"
    extract_reencode(v2_path, 31.0, k1, seg_03_post31, fps, enc_args)

    k2 = max([k for k in kfs if k <= 221.0], default=221.0)
    seg_04_mid1 = v3_dir / "04_mid1_copy.mp4"
    extract_copy(v2_path, k1, k2, seg_04_mid1)

    segments: list[Path] = [seg_01_intro, seg_02_pre20, seg_03_post31, seg_04_mid1]

    if k2 < 221.0:
        seg_04b = v3_dir / "04b_bridge_to_341.mp4"
        extract_reencode(v2_path, k2, 221.0, seg_04b, fps, enc_args)
        segments.append(seg_04b)

    # --- 3. RIFE slow-mo en 3:41-3:47 (221s-227s -> 0.5x) y en clip final (42_MUST -> 0.6x adicional = ~0.5x total) ---
    print("[V3] 3/5 Aplicando RIFE slow-mo a 3:41-3:47 y al clip final...", flush=True)
    raw_341_347 = v3_dir / "raw_341_347.mp4"
    extract_reencode(v2_path, 221.0, 227.0, raw_341_347, fps, enc_args)

    rife_model = load_rife_model(Path(args.rife_dir), Path(args.rife_model))
    seg_05_slow341 = v3_dir / "05_slow_341_347.mp4"
    run_rife_clip(rife_model, raw_341_347, seg_05_slow341, float(fps), 0.5, fps, [*enc_args], device)
    # Normalizar timescale exacto
    seg_05_norm = v3_dir / "05_slow_341_347_norm.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(seg_05_slow341), "-vf", f"fps={fps},format=yuv420p", *enc_args, "-an", str(seg_05_norm),
    ], check=True)
    segments.append(seg_05_norm)

    must_slow_raw = v3_dir / "must_rife_06x.mp4"
    run_rife_clip(rife_model, must_src, must_slow_raw, float(fps), 0.6, fps, [*enc_args], device)

    del rife_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Bloque entre 3:47 (227s) y el inicio del último clip (must_start_v2)
    k3 = next((k for k in kfs if k >= 227.5), 229.0)
    if k3 > 227.0:
        seg_06a = v3_dir / "06a_bridge_347.mp4"
        extract_reencode(v2_path, 227.0, min(k3, must_start_v2), seg_06a, fps, enc_args)
        segments.append(seg_06a)

    k4 = max([k for k in kfs if k <= must_start_v2], default=must_start_v2)
    if k4 > k3:
        seg_06b = v3_dir / "06b_mid2_copy.mp4"
        extract_copy(v2_path, k3, k4, seg_06b)
        segments.append(seg_06b)
    if k4 < must_start_v2 and must_start_v2 > k3:
        seg_06c = v3_dir / "06c_bridge_must.mp4"
        extract_reencode(v2_path, max(k4, k3), must_start_v2, seg_06c, fps, enc_args)
        segments.append(seg_06c)

    # --- 4. Cierre final (MUST) más lento (~0.5x real), texto más grande con reborde negro fijo y fundido largo (4.5s) ---
    print("[V3] 4/5 Cierre: texto grande fijo con reborde negro + fundido a negro 4.5s...", flush=True)
    _, _, _, must_new_dur = probe_video_info(must_slow_raw)
    outro_ass = work_dir / "v3_outro.ass"
    write_bordered_ass(
        outro_ass, w, h, font_name, 148, 104, 7,
        cfg["typography"]["outro_title"],
        cfg["typography"].get("outro_subtitle", ""),
        start_s=max(0.0, must_new_dur - 8.5),
        end_s=max(1.0, must_new_dur - 0.5),
        fad_in_ms=0,
        fad_out_ms=700,
    )
    fade_out_dur = 4.5
    fade_out_start = max(0.0, must_new_dur - 5.3)
    seg_07_outro = v3_dir / "07_outro.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(must_slow_raw),
        "-vf", f"fade=t=out:st={fade_out_start:.3f}:d={fade_out_dur:.3f},ass={outro_ass.as_posix()},fps={fps},format=yuv420p",
        *enc_args, "-an", str(seg_07_outro),
    ], check=True)
    segments.append(seg_07_outro)

    # --- 5. Reensamblar con -c:v copy y audio continuo ---
    total_dur = sum(probe_video_info(p)[3] for p in segments)
    concat_file = work_dir / "v3_concat.txt"
    concat_file.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in segments), encoding="utf-8")

    audio_path = resolve_audio_path(cfg)
    fade_out_audio = float(cfg.get("audio", {}).get("fade_out_sec", 2.5))
    fade_start_audio = max(0.0, total_dur - fade_out_audio)
    af_filter = f"atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,afade=t=out:st={fade_start_audio:.3f}:d={fade_out_audio:.3f}"

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[V3] 5/5 Reensamblando {len(segments)} segmentos ({total_dur:.2f}s) en {out_path}...", flush=True)
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-stream_loop", "-1", "-i", str(audio_path),
        "-af", af_filter,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(out_path),
    ], check=True)
    print(f"[V3] ¡Completado! {out_path} ({total_dur:.2f}s)", flush=True)

    drive_dir = Path(args.drive_out_dir)
    if drive_dir.exists():
        drive_dst = drive_dir / out_path.name
        shutil.copy2(out_path, drive_dst)
        print(f"[V3] Copiado automáticamente a Google Drive: {drive_dst}", flush=True)


if __name__ == "__main__":
    main()
