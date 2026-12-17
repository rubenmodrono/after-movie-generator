import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
import yaml
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def score_segment(video_path: Path, start_s: float, end_s: float, prefer_upper: bool) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = end_s - start_s
    sample_times = np.linspace(start_s + 0.1, max(start_s + 0.1, end_s - 0.1), num=6)

    sharpness_vals, brightness_vals, motion_vals, upper_motion_vals = [], [], [], []
    prev_gray = None

    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness_vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        brightness_vals.append(float(np.mean(gray)))

        if prev_gray is not None and prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, prev_gray)
            motion_vals.append(float(np.mean(diff)))
            h = gray.shape[0]
            upper_motion_vals.append(float(np.mean(diff[: h // 2, :])))
        prev_gray = gray

    cap.release()
    if not sharpness_vals:
        return {"score": 0.0, "sharpness": 0.0, "brightness": 0.0, "motion": 0.0}

    sharp = float(np.mean(sharpness_vals))
    bright = float(np.mean(brightness_vals))
    motion = float(np.mean(motion_vals)) if motion_vals else 0.0
    upper_motion = float(np.mean(upper_motion_vals)) if upper_motion_vals else 0.0

    # Penalización por exposición extrema
    expo_factor = 1.0 if 35 <= bright <= 210 else 0.65
    # Bonus a energía en la mitad superior (DJs levantando brazos / baile)
    motion_score = (upper_motion * 1.4 if prefer_upper else motion) * 2.5
    score = (min(sharp, 400.0) / 4.0 + motion_score) * expo_factor

    return {
        "score": round(score, 2),
        "sharpness": round(sharp, 1),
        "brightness": round(bright, 1),
        "motion": round(motion, 2),
        "duration": round(duration, 2),
    }


def detect_scenes(video_path: Path, threshold: float) -> list[tuple[float, float]]:
    video = open_video(str(video_path))
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=threshold))
    sm.detect_scenes(video)
    scenes = sm.get_scene_list()
    if not scenes:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        total = frames / fps if fps else 0.0
        return [(0.0, round(total, 2))] if total > 0.5 else []
    return [(round(s[0].get_seconds(), 2), round(s[1].get_seconds(), 2)) for s in scenes]


def trim_clip(src: Path, dst: Path, start_s: float, duration_s: float):
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.2f}",
        "-i", str(src),
        "-t", f"{duration_s:.2f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-an",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def run_analyze(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["raw_videos_dir"])
    work_dir = Path(cfg["paths"]["work_dir"])
    trimmed_dir = work_dir / "clips_trimmed"
    trimmed_dir.mkdir(parents=True, exist_ok=True)

    intro_prefix = cfg["narrative_rules"]["intro_prefix"]
    must_prefix = cfg["narrative_rules"]["must_include_prefix"]
    intro_max = cfg["narrative_rules"]["intro_max_clips"]
    max_hl = cfg["narrative_rules"]["max_highlight_clips"]
    clip_dur = float(cfg["narrative_rules"]["raw_clip_duration"])
    threshold = float(cfg["selection"]["scene_threshold"])
    prefer_upper = bool(cfg["selection"]["prefer_upper_motion"])

    videos = sorted([p for p in raw_dir.glob("*") if p.suffix.lower() in VIDEO_EXTS])
    intros, musts, highlights = [], [], []

    for v in videos:
        print(f"[ANALYZE] Escaneando {v.name} ...")
        scenes = detect_scenes(v, threshold)
        for s_start, s_end in scenes:
            if (s_end - s_start) < 1.0:
                continue
            metrics = score_segment(v, s_start, s_end, prefer_upper)
            entry = {
                "source": v.name,
                "start": s_start,
                "end": s_end,
                "trim_duration": min(clip_dur, round(s_end - s_start, 2)),
                **metrics,
            }
            if v.name.startswith(intro_prefix):
                entry["role"] = "INTRO"
                intros.append(entry)
            elif v.name.startswith(must_prefix):
                entry["role"] = "MUST"
                musts.append(entry)
            else:
                entry["role"] = "HIGHLIGHT"
                highlights.append(entry)

    intros = sorted(intros, key=lambda x: x["score"], reverse=True)[:intro_max]
    musts = sorted(musts, key=lambda x: x["start"])
    highlights = sorted(highlights, key=lambda x: x["score"], reverse=True)[:max_hl]

    selected = intros + highlights + musts

    for idx, item in enumerate(selected, start=1):
        out_name = f"{idx:02d}_{item['role']}_{Path(item['source']).stem}.mp4"
        out_path = trimmed_dir / out_name
        trim_clip(raw_dir / item["source"], out_path, item["start"], item["trim_duration"])
        item["trimmed_file"] = str(out_path.as_posix())

    meta_path = work_dir / "scenes_meta.json"
    meta_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ANALYZE] {len(selected)} clips seleccionados ({len(intros)} INTRO, {len(highlights)} HIGHLIGHT, {len(musts)} MUST).")
    print(f"[ANALYZE] Metadatos en {meta_path}")


if __name__ == "__main__":
    run_analyze()
