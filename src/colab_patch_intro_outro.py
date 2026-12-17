import argparse
import shutil
import subprocess
from pathlib import Path

import torch
import yaml

from colab_enhance import (
    detect_gpu_encoder,
    load_rife_model,
    prepare_vertical_clip,
    probe_video_info,
    run_esrgan_clip,
    run_rife_clip,
)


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


def probe_timescale(file_path: Path) -> int:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=time_base",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and "/" in res.stdout:
        try:
            return int(res.stdout.strip().split("/")[1])
        except ValueError:
            pass
    return 15360


def probe_keyframes(file_path: Path) -> list[float]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-skip_frame", "nokey", "-show_entries", "frame=pkt_pts_time",
        "-of", "csv=p=0", str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    kfs = []
    for line in res.stdout.splitlines():
        line = line.strip().rstrip(",")
        if line:
            try:
                kfs.append(float(line))
            except ValueError:
                pass
    return sorted(set(kfs))


def write_single_ass(
    out_ass: Path,
    w: int,
    h: int,
    font_name: str,
    fsize: int,
    sub_size: int,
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
        text += f"\\N{{\\fs{sub_size}\\b0\\i1\\c&H00E6E6E6&}}{subtitle}"

    ass = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Center,{font_name},{fsize},&H00FFFFFF,&H000000FF,&H90000000,&H80000000,1,0,0,0,100,100,3,0,1,2,1,5,60,60,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,{fmt_time(start_s)},{fmt_time(end_s)},Center,,0,0,0,,{text}
"""
    out_ass.write_text(ass, encoding="utf-8")


def build_encode_args(codec: str, crf: int, timescale: int) -> list[str]:
    if codec == "h264_nvenc":
        return [
            "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(crf), "-b:v", "0",
            "-video_track_timescale", str(timescale),
        ]
    return [
        "-c:v", codec, "-preset", "fast", "-crf", str(crf),
        "-video_track_timescale", str(timescale),
    ]


def process_clips_to_4k_norm(
    clip_specs: list[tuple[Path, float]],
    slowmo_dir: Path,
    up_dir: Path,
    norm_dir: Path,
    rife_dir: Path,
    rife_model_dir: Path,
    esrgan_weights: str,
    w: int,
    h: int,
    fps: int,
    eq_filter: str,
    enc_args: list[str],
    gpu_enc: list[str],
    device: torch.device,
) -> list[Path]:
    """Run RIFE + Real-ESRGAN 4K + color normalization only on the requested clips."""
    prep_dir = Path("/tmp/aftermovie_patch_prep")
    for d in (slowmo_dir, up_dir, norm_dir, prep_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"[PATCH] RIFE @ {fps}fps sobre {len(clip_specs)} clips...", flush=True)
    rife_model = load_rife_model(rife_dir, rife_model_dir)
    prep_flags: dict[str, bool] = {}

    for idx, (src, factor) in enumerate(clip_specs, 1):
        dst_slowmo = slowmo_dir / src.name
        prep_file = prep_dir / src.name
        if dst_slowmo.exists() and dst_slowmo.stat().st_size > 10_000:
            _, sh, _, _ = probe_video_info(dst_slowmo)
            prep_flags[src.name] = sh >= h
            print(f"[PATCH RIFE {idx}/{len(clip_specs)}] Saltando (ya existe): {src.name}", flush=True)
        else:
            _, _, pfps, already_4k = prepare_vertical_clip(src, prep_file, max_h_for_4x=960, target_final_h=h)
            prep_flags[src.name] = already_4k
            print(f"[PATCH RIFE {idx}/{len(clip_specs)}] {src.name} ({factor}x @ {fps}fps)...", flush=True)
            run_rife_clip(rife_model, prep_file, dst_slowmo, pfps, factor, fps, gpu_enc, device)
            if prep_file.exists():
                prep_file.unlink()

    del rife_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    from spandrel import ImageModelDescriptor, ModelLoader

    need_esrgan = any(not prep_flags.get(src.name, False) for src, _ in clip_specs)
    esrgan = None
    use_half = False
    if need_esrgan:
        print(f"[PATCH] Cargando Real-ESRGAN ({esrgan_weights})...", flush=True)
        esrgan = ModelLoader(device).load_from_file(esrgan_weights)
        assert isinstance(esrgan, ImageModelDescriptor)
        esrgan.to(device).eval()
        use_half = device.type == "cuda" and esrgan.supports_half
        if use_half:
            esrgan.half()

    vf_norm = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},format=yuv420p{eq_filter}"
    out_norm_files: list[Path] = []

    for idx, (src, _) in enumerate(clip_specs, 1):
        src_slowmo = slowmo_dir / src.name
        dst_up = up_dir / src.name
        dst_norm = norm_dir / src.name
        already_4k = prep_flags.get(src.name, False)

        if dst_up.exists() and dst_up.stat().st_size > 10_000:
            print(f"[PATCH ESRGAN {idx}/{len(clip_specs)}] Saltando (ya existe): {src.name}", flush=True)
        elif already_4k:
            print(f"[PATCH ESRGAN {idx}/{len(clip_specs)}] Ya es 4K, copiando directo: {src.name}", flush=True)
            shutil.copy2(src_slowmo, dst_up)
        else:
            assert esrgan is not None
            print(f"[PATCH ESRGAN {idx}/{len(clip_specs)}] Upscaling 4x: {src.name}...", flush=True)
            run_esrgan_clip(esrgan, esrgan.scale, src_slowmo, dst_up, fps, gpu_enc, device, use_half)

        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(dst_up), "-vf", vf_norm, *enc_args, "-pix_fmt", "yuv420p", "-an", str(dst_norm),
        ], check=True)
        out_norm_files.append(dst_norm)

    if esrgan is not None:
        del esrgan
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return out_norm_files


def main():
    parser = argparse.ArgumentParser(description="Parche rápido 4K desde sesión activa o desde aftermovie_4k_final.mp4 en Drive")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--extra-dir", default="/content/drive/MyDrive/Aftermovie_Input/clips_extra")
    parser.add_argument("--existing-4k", default="/content/drive/MyDrive/Aftermovie_Output/aftermovie_4k_final.mp4")
    parser.add_argument("--rife-dir", default="/content/Practical-RIFE")
    parser.add_argument("--rife-model", default="/content/Practical-RIFE/train_log")
    parser.add_argument("--esrgan-weights", required=True)
    parser.add_argument("--out-file", default="output/aftermovie_4k_final_v2.mp4")
    parser.add_argument("--drive-out-dir", default="/content/drive/MyDrive/Aftermovie_Output")
    args = parser.parse_args()

    cfg = load_config(args.config)
    work_dir = Path(cfg["paths"]["work_dir"])
    norm_dir = work_dir / "clips_norm"
    trimmed_dir = work_dir / "clips_trimmed"

    extra_trimmed = sorted(Path(args.extra_dir).glob("*.mp4"))
    assert len(extra_trimmed) >= 1, f"No se encontraron clips .mp4 en {args.extra_dir}"
    print(f"[PATCH] Clips extra detectados ({len(extra_trimmed)}): {[p.name for p in extra_trimmed]}", flush=True)

    w, h = cfg["video"]["final_resolution"]
    fps = int(cfg["video"]["fps"])
    crf = int(cfg["video"]["crf_final"])

    cg = cfg["video"]["color_grade"]
    eq_filter = (
        f",eq=contrast={cg['contrast']}:saturation={cg['saturation']}:brightness={cg['brightness']}"
        if cg["enabled"] else ""
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_enc = detect_gpu_encoder()
    codec = cfg["video"].get("codec_final", "h264_nvenc" if "h264_nvenc" in gpu_enc else "libx264")
    if "h264_nvenc" in gpu_enc:
        codec = "h264_nvenc"

    upscaled_dir = work_dir / "clips_upscaled"
    existing_norm = sorted(norm_dir.glob("*.mp4"))
    existing_upscaled = sorted(upscaled_dir.glob("*.mp4"))
    local_4k = Path("output/aftermovie_4k_final.mp4")
    drive_4k = Path(args.existing_4k)
    existing_4k_path = drive_4k if drive_4k.exists() else local_4k

    if len(existing_norm) < 42 and not existing_4k_path.exists() and len(existing_upscaled) >= 42:
        print(f"[PATCH] Encontrados {len(existing_upscaled)} clips 4K en {upscaled_dir}; normalizando {42 - len(existing_norm)} faltantes en {norm_dir}...", flush=True)
        norm_dir.mkdir(parents=True, exist_ok=True)
        timescale_tmp = probe_timescale(existing_norm[0]) if existing_norm else 15360
        enc_args_tmp = build_encode_args(codec, crf, timescale_tmp)
        vf_norm_tmp = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},format=yuv420p{eq_filter}"
        for idx_u, up_p in enumerate(existing_upscaled, 1):
            dst_n = norm_dir / up_p.name
            if dst_n.exists() and dst_n.stat().st_size > 10_000:
                continue
            print(f"[PATCH NORM {idx_u}/{len(existing_upscaled)}] {up_p.name}", flush=True)
            subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(up_p), "-vf", vf_norm_tmp, *enc_args_tmp, "-pix_fmt", "yuv420p", "-an", str(dst_n),
            ], check=True)
        existing_norm = sorted(norm_dir.glob("*.mp4"))

    use_existing_4k_split = len(existing_norm) < 42

    if use_existing_4k_split:
        assert existing_4k_path.exists(), (
            f"No hay work/clips_norm/ completo ni existe {drive_4k} ni {local_4k}. "
            "Ejecuta el playbook completo una vez para generar el 4K base."
        )
        print(f"[PATCH] Sesión nueva detectada: reutilizando bloque central de {existing_4k_path} con -c:v copy...", flush=True)
        timescale = probe_timescale(existing_4k_path)
        enc_args = build_encode_args(codec, crf, timescale)

        _, _, _, total_4k_dur = probe_video_info(existing_4k_path)
        kfs = probe_keyframes(existing_4k_path)
        t_cut1 = next((k for k in kfs if k >= 11.0), 11.68)
        t_cut2 = max([k for k in kfs if k <= max(t_cut1 + 5.0, total_4k_dur - 14.5)], default=max(t_cut1 + 5.0, total_4k_dur - 14.7))
        print(f"[PATCH] Keyframes de corte en 4K base: t_cut1={t_cut1:.3f}s | t_cut2={t_cut2:.3f}s (total={total_4k_dur:.2f}s)", flush=True)

        mid_part = work_dir / "clips_extra_norm" / "50_middle_copy.mp4"
        mid_part.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{t_cut1:.6f}", "-to", f"{t_cut2:.6f}",
            "-i", str(existing_4k_path),
            "-c:v", "copy", "-an", str(mid_part),
        ], check=True)

        all_trimmed = sorted(trimmed_dir.glob("*.mp4"))
        assert len(all_trimmed) >= 3, f"Faltan clips en {trimmed_dir} (recuerda ejecutar primero la Celda 1 para cargar desde Drive)"
        must_factor = float(cfg["narrative_rules"].get("must_slowmo_factor", 0.85))
        default_factor = float(cfg["slowmo"].get("factor", 0.5))

        specs = [
            (all_trimmed[0], default_factor),
            (all_trimmed[1], default_factor),
            *[(p, default_factor) for p in extra_trimmed],
            (all_trimmed[-1], must_factor),
        ]
        norm_outputs = process_clips_to_4k_norm(
            specs,
            work_dir / "clips_extra_slowmo",
            work_dir / "clips_extra_upscaled",
            work_dir / "clips_extra_norm",
            Path(args.rife_dir),
            Path(args.rife_model),
            args.esrgan_weights,
            w, h, fps, eq_filter, enc_args, gpu_enc, device,
        )
        intro_sources = norm_outputs[:2]
        extra_norm_files = norm_outputs[2:-1]
        middle_files = [mid_part]
        must_src = norm_outputs[-1]
    else:
        timescale = probe_timescale(existing_norm[2])
        enc_args = build_encode_args(codec, crf, timescale)
        default_factor = float(cfg["slowmo"].get("factor", 0.5))
        extra_norm_files = process_clips_to_4k_norm(
            [(p, default_factor) for p in extra_trimmed],
            work_dir / "clips_extra_slowmo",
            work_dir / "clips_extra_upscaled",
            work_dir / "clips_extra_norm",
            Path(args.rife_dir),
            Path(args.rife_model),
            args.esrgan_weights,
            w, h, fps, eq_filter, enc_args, gpu_enc, device,
        )
        intro_sources = existing_norm[:2]
        middle_files = existing_norm[2:-1]
        must_src = existing_norm[-1]

    # Parchear inicio (clips 01 + 02): fade desde negro + texto fijo quemado
    extra_norm_dir = work_dir / "clips_extra_norm"
    print("[PATCH] Generando inicio desde negro con texto fijo y cierre con texto grande fijo + fundido a negro...", flush=True)
    intro_raw_concat = work_dir / "patch_intro_concat.txt"
    intro_raw_concat.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in intro_sources),
        encoding="utf-8",
    )
    intro_dur = sum(probe_video_info(p)[3] for p in intro_sources)

    font_name = cfg["typography"].get("font_name", "Georgia")
    fsize = int(cfg["typography"]["font_size_final"])
    sub_size = int(fsize * 0.72)

    intro_ass = work_dir / "patch_intro.ass"
    write_single_ass(
        intro_ass, w, h, font_name, fsize, sub_size,
        cfg["typography"]["intro_title"],
        cfg["typography"]["intro_subtitle"],
        start_s=0.0,
        end_s=min(8.0, max(5.5, intro_dur - 1.5)),
        fad_in_ms=0,
        fad_out_ms=600,
    )
    intro_patched = extra_norm_dir / "00_intro_patched.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(intro_raw_concat),
        "-vf", f"fade=t=in:st=0:d=1.8,ass={intro_ass.as_posix()},fps={fps},format=yuv420p",
        *enc_args, "-an", str(intro_patched),
    ], check=True)

    # Parchear cierre (clip 42 MUST): texto más grande y fijo + fundido a negro
    _, _, _, must_dur = probe_video_info(must_src)
    outro_fsize = int(round(fsize * 1.33))
    outro_sub_size = int(round(outro_fsize * 0.70))
    outro_ass = work_dir / "patch_outro.ass"
    write_single_ass(
        outro_ass, w, h, font_name, outro_fsize, outro_sub_size,
        cfg["typography"]["outro_title"],
        cfg["typography"].get("outro_subtitle", ""),
        start_s=max(0.0, must_dur - 6.8),
        end_s=max(1.0, must_dur - 0.5),
        fad_in_ms=0,
        fad_out_ms=500,
    )
    fade_out_dur = 2.4
    fade_out_start = max(0.0, must_dur - 3.5)
    outro_patched = extra_norm_dir / "99_outro_patched.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(must_src),
        "-vf", f"fade=t=out:st={fade_out_start:.3f}:d={fade_out_dur:.3f},ass={outro_ass.as_posix()},fps={fps},format=yuv420p",
        *enc_args, "-an", str(outro_patched),
    ], check=True)

    # Reensamblar todo con -c:v copy + audio continuo
    final_sequence = [intro_patched, *extra_norm_files, *middle_files, outro_patched]
    total_dur = sum(probe_video_info(p)[3] for p in final_sequence)
    concat_file = work_dir / "patch_concat_final.txt"
    concat_file.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in final_sequence),
        encoding="utf-8",
    )

    audio_path = resolve_audio_path(cfg)
    fade_out_audio = float(cfg.get("audio", {}).get("fade_out_sec", 2.5))
    fade_start_audio = max(0.0, total_dur - fade_out_audio)
    af_filter = f"atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,afade=t=out:st={fade_start_audio:.3f}:d={fade_out_audio:.3f}"

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[PATCH] Reensamblando {len(final_sequence)} segmentos ({total_dur:.2f}s) con -c:v copy...", flush=True)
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
    print(f"[PATCH] ¡Listo! Vídeo final actualizado en {out_path} ({total_dur:.2f}s)", flush=True)

    drive_dir = Path(args.drive_out_dir)
    if drive_dir.exists():
        drive_dst = drive_dir / out_path.name
        shutil.copy2(out_path, drive_dst)
        print(f"[PATCH] Copiado automáticamente a Google Drive: {drive_dst}", flush=True)


if __name__ == "__main__":
    main()
