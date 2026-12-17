import json
from pathlib import Path
import librosa
import numpy as np
import yaml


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

    raise FileNotFoundError(f"No se encontró archivo MP3 en {configured} ni en {configured.parent}")


def run_audio_sync(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    audio_path = resolve_audio_path(cfg)
    work_dir = Path(cfg["paths"]["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"[AUDIO_SYNC] Analizando pista: {audio_path}")
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    duration_s = round(float(librosa.get_duration(y=y, sr=sr)), 2)

    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    bpm = round(float(np.atleast_1d(tempo)[0]), 2)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    beats_per_cut = int(cfg.get("audio", {}).get("beats_per_cut", 8))
    slowmo_cfg = cfg.get("slowmo", {})
    slowmo_factor = float(slowmo_cfg.get("factor", 0.5)) if slowmo_cfg.get("enabled", True) else 1.0

    seconds_per_beat = 60.0 / bpm if bpm > 0 else 0.5
    ideal_final_clip_sec = round(seconds_per_beat * beats_per_cut, 2)
    ideal_raw_clip_sec = round(ideal_final_clip_sec * slowmo_factor, 2)

    result = {
        "audio_file": str(audio_path.as_posix()),
        "duration_s": duration_s,
        "bpm": bpm,
        "beats_per_cut": beats_per_cut,
        "seconds_per_beat": round(seconds_per_beat, 4),
        "slowmo_factor": slowmo_factor,
        "ideal_final_clip_sec": ideal_final_clip_sec,
        "ideal_raw_clip_sec": ideal_raw_clip_sec,
        "beat_count": int(len(beat_times)),
    }

    out_path = work_dir / "audio_sync.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[AUDIO_SYNC] BPM detectado: {bpm} | Duración audio: {duration_s}s | "
        f"Duración ideal de plano ({beats_per_cut} beats): {ideal_final_clip_sec}s final "
        f"({ideal_raw_clip_sec}s en bruto a {slowmo_factor}x)"
    )
    print(f"[AUDIO_SYNC] Guardado en {out_path}")


if __name__ == "__main__":
    run_audio_sync()
