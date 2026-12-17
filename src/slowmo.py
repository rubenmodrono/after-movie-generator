import json
import subprocess
from pathlib import Path
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_slowmo_ffmpeg(src: Path, dst: Path, factor: float, fps: int):
    pts = round(1.0 / factor, 4)
    # minterpolate en modo blend es rápido en CPU barebone; para RIFE real usa Google Colab T4
    vf = f"setpts={pts}*PTS,minterpolate=fps={fps}:mi_mode=blend"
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

    meta_path = work_dir / "scenes_meta.json"
    items = json.loads(meta_path.read_text(encoding="utf-8"))
    factor = float(cfg["slowmo"]["factor"])
    fps = int(cfg["video"]["fps"])

    for item in items:
        src = Path(item["trimmed_file"])
        dst = out_dir / src.name
        print(f"[SLOWMO] {src.name} -> {factor}x")
        apply_slowmo_ffmpeg(src, dst, factor, fps)
        item["slowmo_file"] = str(dst.as_posix())

    meta_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SLOWMO] Listo en {out_dir}")


if __name__ == "__main__":
    run_slowmo()
