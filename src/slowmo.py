from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
from pathlib import Path
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_slowmo_ffmpeg(src: Path, dst: Path, factor: float, fps: int, target_res: tuple[int, int] | None):
    pts = round(1.0 / factor, 4)
    scale_prefix = ""
    if target_res is not None:
        w, h = target_res
        scale_prefix = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"

    # minterpolate en modo blend es rápido en CPU barebone; para RIFE real usa Google Colab T4
    vf = f"{scale_prefix}setpts={pts}*PTS,minterpolate=fps={fps}:mi_mode=blend"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-an",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def run_slowmo(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    work_dir = Path(cfg["paths"]["work_dir"])
    out_dir = work_dir / "clips_slowmo"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_mp4 in out_dir.glob("*.mp4"):
        old_mp4.unlink()

    meta_path = work_dir / "scenes_meta.json"
    items = json.loads(meta_path.read_text(encoding="utf-8"))
    default_factor = float(cfg["slowmo"]["factor"]) if cfg["slowmo"]["enabled"] else 1.0
    fps = int(cfg["video"]["fps"])
    is_final = cfg["project"]["mode"] == "final"
    target_res = None if is_final else tuple(cfg["video"]["draft_resolution"])

    def _process(item):
        src = Path(item["trimmed_file"])
        dst = out_dir / src.name
        item_factor = float(item.get("slowmo_factor", default_factor))
        print(f"[SLOWMO] {src.name} -> {item_factor}x", flush=True)
        apply_slowmo_ffmpeg(src, dst, item_factor, fps, target_res)
        item["slowmo_factor"] = item_factor
        item["slowmo_file"] = str(dst.as_posix())

    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as pool:
        list(pool.map(_process, items))

    meta_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SLOWMO] Listo en {out_dir}")


if __name__ == "__main__":
    run_slowmo()
