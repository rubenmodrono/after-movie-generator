import argparse
import importlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def detect_gpu_encoder() -> list[str]:
    """Use h264_nvenc on Colab T4 when available and functional, else libx264."""
    test_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1",
        "-c:v", "h264_nvenc", "-preset", "p4", "-f", "null", "-",
    ]
    res = subprocess.run(test_cmd, capture_output=True)
    if res.returncode == 0:
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "15", "-b:v", "0"]
    return ["-c:v", "libx264", "-preset", "fast", "-crf", "15"]


def probe_video_info(file_path: Path) -> tuple[int, int, float, float]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate:format=duration",
        "-of", "json", str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    stream = data["streams"][0]
    w, h = int(stream["width"]), int(stream["height"])

    def _parse_fps(rate_str: str) -> float:
        if not rate_str or rate_str == "0/0":
            return 0.0
        num, den = rate_str.split("/")
        return float(num) / float(den) if float(den) else 0.0

    fps = _parse_fps(stream.get("avg_frame_rate", "")) or _parse_fps(stream.get("r_frame_rate", "")) or 30.0
    duration = float(data.get("format", {}).get("duration", 0.0))
    return w, h, fps, duration


def prepare_vertical_clip(src: Path, dst: Path, max_h_for_4x: int = 960, target_final_h: int = 3840) -> tuple[int, int, float, bool]:
    """Center-crop to 9:16 vertical and cap height at 960px before 4x upscaling (unless already 4K)."""
    w, h, fps, _ = probe_video_info(src)

    # Compute exact 9:16 center crop dimensions inside source
    if (w / h) > (9.0 / 16.0):
        crop_h = h
        crop_w = int(round(h * 9.0 / 16.0))
    else:
        crop_w = w
        crop_h = int(round(w * 16.0 / 9.0))

    crop_w -= crop_w % 2
    crop_h -= crop_h % 2

    already_4k = crop_h >= target_final_h
    vf_parts = [f"crop={crop_w}:{crop_h}"]
    if not already_4k and crop_h > max_h_for_4x:
        # 540x960 upscaled 4x == 2160x3840 exact
        vf_parts.append(f"scale=540:{max_h_for_4x}:flags=lanczos")

    vf_parts.append("format=yuv420p")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-vf", ",".join(vf_parts),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12",
        "-an", str(dst),
    ]
    subprocess.run(cmd, check=True)
    pw, ph, pfps, _ = probe_video_info(dst)
    return pw, ph, pfps, already_4k


def load_rife_model(rife_dir: Path, model_dir: Path):
    if str(rife_dir) not in sys.path:
        sys.path.insert(0, str(rife_dir))
    if str(model_dir.parent) not in sys.path:
        sys.path.insert(0, str(model_dir.parent))
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))

    rife_mod = importlib.import_module("train_log.RIFE_HDv3")
    model = rife_mod.Model()
    model.load_model(str(model_dir), -1)
    model.eval()
    model.device()
    return model


def pad_to_multiple(tensor: torch.Tensor, mult: int = 128) -> tuple[torch.Tensor, int, int]:
    _, _, h, w = tensor.shape
    ph = ((h - 1) // mult + 1) * mult
    pw = ((w - 1) // mult + 1) * mult
    padded = F.pad(tensor, (0, pw - w, 0, ph - h))
    return padded, h, w


def run_rife_clip(
    model,
    src_prep: Path,
    dst_slowmo: Path,
    src_fps: float,
    slowmo_factor: float,
    target_fps: int,
    encode_args: list[str],
    device: torch.device,
):
    cap = cv2.VideoCapture(str(src_prep))
    ok, prev_bgr = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"No se pudo leer {src_prep}")

    h, w = prev_bgr.shape[:2]
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    # Enough RIFE frames so slow-mo playback hits target_fps cleanly without duplicates
    needed_src_equiv_fps = target_fps / slowmo_factor
    multi = max(2, math.ceil(needed_src_equiv_fps / max(src_fps, 1.0)))
    multi = min(multi, 8)
    rife_stream_fps = src_fps * multi
    pts_mult = 1.0 / slowmo_factor
    flow_scale = 0.5 if max(h, w) > 1920 else 1.0

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{rife_stream_fps:.4f}",
        "-i", "-",
        "-vf", f"setpts={pts_mult:.6f}*PTS,fps={target_fps}",
        *encode_args,
        "-pix_fmt", "yuv420p",
        "-an", str(dst_slowmo),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    def _to_tensor(bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        t, _, _ = pad_to_multiple(t, 128)
        return t

    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        I0 = _to_tensor(prev_bgr)
        pbar = tqdm(total=max(total_frames - 1, 1), desc=f"RIFE {dst_slowmo.name} ({multi}x)", leave=False)
        while True:
            ok, next_bgr = cap.read()
            if not ok:
                break
            I1 = _to_tensor(next_bgr)
            proc.stdin.write(prev_bgr.tobytes())
            for step in range(1, multi):
                mid = model.inference(I0, I1, timestep=step / multi, scale=flow_scale)
                mid_np = (mid[0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
                proc.stdin.write(cv2.cvtColor(mid_np, cv2.COLOR_RGB2BGR).tobytes())
            I0 = I1
            prev_bgr = next_bgr
            pbar.update(1)
        pbar.close()
        proc.stdin.write(prev_bgr.tobytes())

    cap.release()
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg falló en RIFE para {dst_slowmo}")


def upscale_tiled_fp16(model, img_tensor: torch.Tensor, scale: int, tile_size: int = 512, tile_pad: int = 16) -> torch.Tensor:
    """Tile-based Real-ESRGAN inference to prevent CUDA OOM on 16GB T4 GPUs."""
    batch, ch, h, w = img_tensor.shape
    if h <= tile_size and w <= tile_size:
        return model(img_tensor)

    output = img_tensor.new_zeros((batch, ch, h * scale, w * scale))
    tiles_x = math.ceil(w / tile_size)
    tiles_y = math.ceil(h / tile_size)

    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_size
            ofs_y = y * tile_size
            in_x0 = max(ofs_x - tile_pad, 0)
            in_x1 = min(ofs_x + tile_size + tile_pad, w)
            in_y0 = max(ofs_y - tile_pad, 0)
            in_y1 = min(ofs_y + tile_size + tile_pad, h)

            patch = img_tensor[:, :, in_y0:in_y1, in_x0:in_x1]
            out_patch = model(patch)

            out_x0 = ofs_x * scale
            out_x1 = min(ofs_x + tile_size, w) * scale
            out_y0 = ofs_y * scale
            out_y1 = min(ofs_y + tile_size, h) * scale

            crop_x0 = (ofs_x - in_x0) * scale
            crop_x1 = crop_x0 + (out_x1 - out_x0)
            crop_y0 = (ofs_y - in_y0) * scale
            crop_y1 = crop_y0 + (out_y1 - out_y0)

            output[:, :, out_y0:out_y1, out_x0:out_x1] = out_patch[:, :, crop_y0:crop_y1, crop_x0:crop_x1]
    return output


def run_esrgan_clip(
    esrgan_model,
    scale: int,
    src_slowmo: Path,
    dst_upscaled: Path,
    target_fps: int,
    encode_args: list[str],
    device: torch.device,
    use_half: bool,
):
    cap = cv2.VideoCapture(str(src_slowmo))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    out_w, out_h = w * scale, h * scale

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{out_w}x{out_h}", "-r", str(target_fps),
        "-i", "-",
        *encode_args,
        "-pix_fmt", "yuv420p",
        "-an", str(dst_upscaled),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    with torch.inference_mode():
        pbar = tqdm(total=total_frames, desc=f"ESRGAN {dst_upscaled.name}", leave=False)
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb).to(device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            if use_half:
                t = t.half()
            out_t = upscale_tiled_fp16(esrgan_model, t, scale=scale)
            out_np = (out_t.squeeze(0).clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
            proc.stdin.write(out_np.tobytes())
            pbar.update(1)
        pbar.close()

    cap.release()
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg falló en Real-ESRGAN para {dst_upscaled}")


def main():
    parser = argparse.ArgumentParser(description="Colab GPU T4 pipeline: RIFE + Real-ESRGAN 4K")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--rife-dir", required=True)
    parser.add_argument("--rife-model", required=True)
    parser.add_argument("--esrgan-weights", required=True)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    work_dir = Path(cfg["paths"]["work_dir"])
    slowmo_dir = work_dir / "clips_slowmo"
    upscaled_dir = work_dir / "clips_upscaled"
    prep_dir = Path("/tmp/aftermovie_prep")
    slowmo_dir.mkdir(parents=True, exist_ok=True)
    upscaled_dir.mkdir(parents=True, exist_ok=True)
    prep_dir.mkdir(parents=True, exist_ok=True)

    meta_path = work_dir / "scenes_meta.json"
    items = json.loads(meta_path.read_text(encoding="utf-8"))
    target_fps = int(cfg["video"]["fps"])
    default_factor = float(cfg["slowmo"]["factor"]) if cfg["slowmo"]["enabled"] else 1.0
    final_h = int(cfg["video"]["final_resolution"][1])
    resume = not args.no_resume

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encode_args = detect_gpu_encoder()
    print(f"[COLAB] Dispositivo: {device} | Encoder: {' '.join(encode_args)}")

    # --- Fase A: RIFE slow-motion ---
    print("[COLAB] Cargando modelo RIFE...", flush=True)
    rife_model = load_rife_model(Path(args.rife_dir), Path(args.rife_model))

    prep_flags: dict[str, bool] = {}
    t_rife = time.monotonic()
    total = len(items)
    for idx, item in enumerate(items, 1):
        src = Path(item["trimmed_file"])
        dst_slowmo = slowmo_dir / src.name
        prep_file = prep_dir / src.name
        factor = float(item.get("slowmo_factor", default_factor))
        pct = (idx / max(total, 1)) * 100.0

        if resume and dst_slowmo.exists() and dst_slowmo.stat().st_size > 10_000:
            _, sh, _, _ = probe_video_info(dst_slowmo)
            prep_flags[src.name] = sh >= final_h
            print(f"[RIFE {idx}/{total} ({pct:.1f}%)] Saltando (ya existe): {src.name}", flush=True)
        else:
            _, ph, pfps, already_4k = prepare_vertical_clip(src, prep_file, max_h_for_4x=960, target_final_h=final_h)
            prep_flags[src.name] = already_4k
            print(f"[RIFE {idx}/{total} ({pct:.1f}%)] Procesando {src.name} ({factor}x @ {target_fps}fps)...", flush=True)
            run_rife_clip(rife_model, prep_file, dst_slowmo, pfps, factor, target_fps, encode_args, device)
            if prep_file.exists():
                prep_file.unlink()
            elapsed = time.monotonic() - t_rife
            if idx < total:
                eta_s = int((elapsed / idx) * (total - idx))
                print(f"[RIFE {idx}/{total} ({pct:.1f}%)] Listo | ETA fase RIFE: {eta_s // 60}m {eta_s % 60:02d}s", flush=True)

        item["slowmo_file"] = dst_slowmo.as_posix()
        meta_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    del rife_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- Fase B: Real-ESRGAN 4K ---
    from spandrel import ImageModelDescriptor, ModelLoader

    print(f"[COLAB] Cargando Real-ESRGAN ({args.esrgan_weights})...", flush=True)
    esrgan = ModelLoader(device).load_from_file(args.esrgan_weights)
    assert isinstance(esrgan, ImageModelDescriptor)
    esrgan.to(device).eval()
    use_half = device.type == "cuda" and esrgan.supports_half
    if use_half:
        esrgan.half()

    t_esr = time.monotonic()
    for idx, item in enumerate(items, 1):
        src_slowmo = Path(item["slowmo_file"])
        dst_up = upscaled_dir / src_slowmo.name
        already_4k = prep_flags.get(src_slowmo.name, False)
        pct = (idx / max(total, 1)) * 100.0

        if resume and dst_up.exists() and dst_up.stat().st_size > 10_000:
            print(f"[ESRGAN {idx}/{total} ({pct:.1f}%)] Saltando (ya existe): {src_slowmo.name}", flush=True)
        elif already_4k:
            print(f"[ESRGAN {idx}/{total} ({pct:.1f}%)] Ya es 4K, copiando directo: {src_slowmo.name}", flush=True)
            shutil.copy2(src_slowmo, dst_up)
        else:
            print(f"[ESRGAN {idx}/{total} ({pct:.1f}%)] Upscaling 4x: {src_slowmo.name}...", flush=True)
            run_esrgan_clip(esrgan, esrgan.scale, src_slowmo, dst_up, target_fps, encode_args, device, use_half)
            elapsed = time.monotonic() - t_esr
            if idx < total:
                eta_s = int((elapsed / idx) * (total - idx))
                print(f"[ESRGAN {idx}/{total} ({pct:.1f}%)] Listo | ETA fase 4K: {eta_s // 60}m {eta_s % 60:02d}s", flush=True)

        item["upscaled_file"] = dst_up.as_posix()
        meta_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[COLAB] ¡Completado! Clips 4K listos en {upscaled_dir}")


if __name__ == "__main__":
    main()
