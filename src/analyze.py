from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import os
import random
import subprocess
from pathlib import Path
import cv2
import numpy as np
import yaml
from scenedetect import open_video, SceneManager
from scenedetect.detector import SceneDetector
from scenedetect.detectors import ContentDetector

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def probe_video_info(video_path: Path) -> tuple[float, int]:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width:format=duration",
        "-of", "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        try:
            data = json.loads(res.stdout)
            dur = round(float(data.get("format", {}).get("duration", 0.0)), 2)
            streams = data.get("streams", [])
            w = int(streams[0].get("width", 0)) if streams else 0
            return dur, w
        except (ValueError, KeyError, IndexError):
            pass
    return 0.0, 0


class MetricCollector(SceneDetector):
    """Muestrea métricas visuales en el mismo paso que ContentDetector."""

    def __init__(self, sample_interval_s: float = 0.35):
        super().__init__()
        self.sample_interval_s = sample_interval_s
        self.last_t: float | None = None
        self.prev_gray: np.ndarray | None = None
        self.samples: list[tuple[float, float, float, float | None, float | None]] = []

    def process_frame(self, timecode, frame_img: np.ndarray) -> list:
        t = float(timecode.seconds)
        if self.last_t is not None and (t - self.last_t) < self.sample_interval_s:
            return []

        gray = cv2.cvtColor(frame_img, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        bright = float(np.mean(gray))

        motion = None
        upper = None
        if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, self.prev_gray)
            motion = float(np.mean(diff))
            upper = float(np.mean(diff[: gray.shape[0] // 2, :]))

        self.samples.append((t, sharp, bright, motion, upper))
        self.prev_gray = gray
        self.last_t = t
        return []


def compute_metrics(
    samples: list[tuple[float, float, float, float | None, float | None]],
    duration: float,
    prefer_upper: bool,
) -> dict:
    if not samples:
        return {"score": 0.0, "sharpness": 0.0, "brightness": 0.0, "motion": 0.0, "duration": round(duration, 2)}

    sharp = float(np.mean([s[1] for s in samples]))
    bright = float(np.mean([s[2] for s in samples]))
    motions = [s[3] for s in samples if s[3] is not None]
    uppers = [s[4] for s in samples if s[4] is not None]
    motion = float(np.mean(motions)) if motions else 0.0
    upper_motion = float(np.mean(uppers)) if uppers else 0.0

    expo_factor = 1.0 if 35 <= bright <= 210 else 0.65
    motion_score = (upper_motion * 1.4 if prefer_upper else motion) * 2.5
    score = (min(sharp, 400.0) / 4.0 + motion_score) * expo_factor

    return {
        "score": round(score, 2),
        "sharpness": round(sharp, 1),
        "brightness": round(bright, 1),
        "motion": round(motion, 2),
        "duration": round(duration, 2),
    }


def score_segment(video_path: Path, start_s: float, end_s: float, prefer_upper: bool) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    duration = max(0.0, end_s - start_s)
    samples = []
    prev_gray = None
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(start_s * 1000.0))
        for i in range(18):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if i % 3 != 0:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            bright = float(np.mean(gray))
            motion, upper = None, None
            if prev_gray is not None and prev_gray.shape == gray.shape:
                diff = cv2.absdiff(gray, prev_gray)
                motion = float(np.mean(diff))
                upper = float(np.mean(diff[: gray.shape[0] // 2, :]))
            samples.append((start_s, sharp, bright, motion, upper))
            prev_gray = gray
    finally:
        cap.release()
    return compute_metrics(samples, duration, prefer_upper)


def analyze_4k_sampled(v: Path, total_dur: float, clip_dur: float, prefer_upper: bool, role: str, slowmo_factor: float) -> list[dict]:
    if total_dur <= 1.0:
        return []
    win = max(clip_dur, 2.5)
    anchors = np.linspace(max(0.5, total_dur * 0.1), max(0.5, total_dur - win - 0.5), num=6)
    entries = []
    cap = cv2.VideoCapture(str(v))
    try:
        for start_s in anchors:
            start_s = round(float(start_s), 2)
            end_s = round(min(total_dur, start_s + win), 2)
            if (end_s - start_s) < 1.0:
                continue
            cap.set(cv2.CAP_PROP_POS_MSEC, float(start_s * 1000.0))
            samples = []
            prev_gray = None
            for i in range(16):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if i % 4 != 0:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                bright = float(np.mean(gray))
                motion, upper = None, None
                if prev_gray is not None and prev_gray.shape == gray.shape:
                    diff = cv2.absdiff(gray, prev_gray)
                    motion = float(np.mean(diff))
                    upper = float(np.mean(diff[: gray.shape[0] // 2, :]))
                samples.append((start_s, sharp, bright, motion, upper))
                prev_gray = gray
            metrics = compute_metrics(samples, end_s - start_s, prefer_upper)
            if metrics["score"] > 0.0:
                entries.append({
                    "source": v.name,
                    "start": start_s,
                    "end": end_s,
                    "trim_duration": min(clip_dur, round(end_s - start_s, 2)),
                    "slowmo_factor": slowmo_factor,
                    "role": role,
                    **metrics,
                })
    finally:
        cap.release()
    return entries


def analyze_single_video(args: tuple) -> tuple[str, list[dict]]:
    v_str, threshold, clip_dur, prefer_upper, intro_prefix, must_prefix, must_start_sec, must_duration_sec, must_slowmo_factor, default_slowmo_factor = args
    v = Path(v_str)
    total_dur, width = probe_video_info(v)

    if v.name.startswith(must_prefix):
        start_s = round(min(must_start_sec, max(0.0, total_dur - 1.0)), 2) if total_dur > 0 else must_start_sec
        end_s = round(min(total_dur, start_s + must_duration_sec), 2) if total_dur > 0 else (start_s + must_duration_sec)
        dur_s = round(max(0.5, end_s - start_s), 2)
        metrics = score_segment(v, start_s, end_s, prefer_upper)
        return v.name, [{
            "source": v.name,
            "start": start_s,
            "end": end_s,
            "trim_duration": dur_s,
            "slowmo_factor": must_slowmo_factor,
            "role": "MUST",
            **metrics,
        }]

    role = "INTRO" if v.name.startswith(intro_prefix) else "HIGHLIGHT"
    if width >= 1920 and total_dur > 0:
        return v.name, analyze_4k_sampled(v, total_dur, clip_dur, prefer_upper, role, default_slowmo_factor)

    collector = MetricCollector(sample_interval_s=0.35)
    try:
        video = open_video(str(v))
        sm = SceneManager()
        sm.add_detector(ContentDetector(threshold=threshold))
        sm.add_detector(collector)
        sm.detect_scenes(video, frame_skip=3)
        scenes = [(round(s[0].seconds, 2), round(s[1].seconds, 2)) for s in sm.get_scene_list()]
    except Exception as exc:
        print(f"[ANALYZE] Aviso en {v.name}: {exc}", flush=True)
        scenes = []

    if not scenes and total_dur > 0.5:
        step = max(clip_dur * 2.0, 5.0)
        t = 0.0
        while t + 1.0 < total_dur:
            scenes.append((round(t, 2), round(min(total_dur, t + step), 2)))
            t += step

    entries = []
    for s_start, s_end in scenes:
        if (s_end - s_start) < 1.0:
            continue
        seg_samples = [s for s in collector.samples if s_start <= s[0] <= s_end]
        if not seg_samples and collector.samples:
            mid = (s_start + s_end) / 2.0
            nearest = min(collector.samples, key=lambda s: abs(s[0] - mid))
            seg_samples = [nearest]
        metrics = compute_metrics(seg_samples, s_end - s_start, prefer_upper)
        if metrics["score"] <= 0.0:
            continue
        entries.append({
            "source": v.name,
            "start": s_start,
            "end": s_end,
            "trim_duration": min(clip_dur, round(s_end - s_start, 2)),
            "slowmo_factor": default_slowmo_factor,
            "role": role,
            **metrics,
        })

    return v.name, entries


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


def select_highlights_random_unique(candidates: list[dict], limit: int, min_pref_dur: float = 1.8) -> list[dict]:
    if not candidates or limit <= 0:
        return []

    rng = random.Random()
    by_source: dict[str, list[dict]] = {}
    for item in candidates:
        by_source.setdefault(item["source"], []).append(item)

    sources = list(by_source.keys())
    rng.shuffle(sources)

    picked = []
    used_indices: dict[str, set[int]] = {s: set() for s in sources}

    # Ronda 1: 1 escena aleatoria de cada vídeo distinto primero
    for src in sources:
        pool = by_source[src]
        long_enough = [(i, x) for i, x in enumerate(pool) if (x["end"] - x["start"]) >= min_pref_dur]
        choices = long_enough if long_enough else list(enumerate(pool))
        idx_choice, chosen = rng.choice(choices)
        used_indices[src].add(idx_choice)
        picked.append(chosen)
        if len(picked) >= limit:
            break

    # Rondas adicionales solo si faltan clips tras incluir todos los vídeos únicos
    while len(picked) < limit:
        added_in_round = False
        rng.shuffle(sources)
        for src in sources:
            pool = by_source[src]
            remaining = [(i, x) for i, x in enumerate(pool) if i not in used_indices[src]]
            if not remaining:
                continue
            long_enough = [(i, x) for i, x in remaining if (x["end"] - x["start"]) >= min_pref_dur]
            idx_choice, chosen = rng.choice(long_enough if long_enough else remaining)
            used_indices[src].add(idx_choice)
            picked.append(chosen)
            added_in_round = True
            if len(picked) >= limit:
                break
        if not added_in_round:
            break

    rng.shuffle(picked)
    # Evitar dos clips consecutivos del mismo vídeo fuente si hubo rondas extra
    for i in range(1, len(picked)):
        if picked[i]["source"] == picked[i - 1]["source"]:
            for j in range(i + 1, len(picked)):
                if picked[j]["source"] != picked[i - 1]["source"]:
                    picked[i], picked[j] = picked[j], picked[i]
                    break
    return picked


def select_intros(intros: list[dict], intro_max: int) -> list[dict]:
    if intro_max <= 0:
        return []
    mov_intros = [x for x in intros if x["source"].lower().endswith(".mov")]
    mp4_intros = [x for x in intros if x["source"].lower().endswith(".mp4")]
    other_intros = [x for x in intros if x not in mov_intros and x not in mp4_intros]

    if mov_intros and mp4_intros and intro_max >= 2:
        mov_slots = max(1, intro_max - 1)
        chosen_mov = select_highlights_random_unique(mov_intros, mov_slots)
        chosen_mp4 = select_highlights_random_unique(mp4_intros, intro_max - len(chosen_mov))
        return chosen_mov + chosen_mp4

    ordered = sorted(mov_intros, key=lambda x: x["score"], reverse=True) + \
              sorted(mp4_intros, key=lambda x: x["score"], reverse=True) + \
              sorted(other_intros, key=lambda x: x["score"], reverse=True)
    return ordered[:intro_max]


def resolve_clip_duration(cfg: dict, work_dir: Path) -> float:
    sync_path = work_dir / "audio_sync.json"
    if sync_path.exists():
        sync_data = json.loads(sync_path.read_text(encoding="utf-8"))
        ideal_raw = float(sync_data.get("ideal_raw_clip_sec", 0.0))
        if ideal_raw > 0:
            clamped = round(max(1.2, min(4.0, ideal_raw)), 2)
            print(f"[ANALYZE] Usando duración sincronizada por BPM: {clamped}s (ideal bruto: {ideal_raw}s)", flush=True)
            return clamped
    return float(cfg["narrative_rules"]["raw_clip_duration"])


def run_analyze(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["raw_videos_dir"])
    work_dir = Path(cfg["paths"]["work_dir"])
    trimmed_dir = work_dir / "clips_trimmed"
    trimmed_dir.mkdir(parents=True, exist_ok=True)
    for old_mp4 in trimmed_dir.glob("*.mp4"):
        old_mp4.unlink()

    rules = cfg["narrative_rules"]
    intro_prefix = rules["intro_prefix"]
    must_prefix = rules["must_include_prefix"]
    intro_max = int(rules["intro_max_clips"])
    max_hl = int(rules["max_highlight_clips"])
    must_start_sec = float(rules.get("must_start_sec", 46.0))
    must_duration_sec = float(rules.get("must_duration_sec", 12.5))
    must_slowmo_factor = float(rules.get("must_slowmo_factor", 0.85))
    default_slowmo_factor = float(cfg["slowmo"]["factor"]) if cfg["slowmo"]["enabled"] else 1.0

    clip_dur = resolve_clip_duration(cfg, work_dir)
    sel_cfg = cfg["selection"]
    threshold = float(sel_cfg["scene_threshold"])
    min_sharp = float(sel_cfg.get("min_sharpness", 0.0))
    min_bright = float(sel_cfg.get("min_brightness", 0.0))
    max_bright = float(sel_cfg.get("max_brightness", 255.0))
    prefer_upper = bool(sel_cfg["prefer_upper_motion"])

    videos = sorted([p for p in raw_dir.glob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS])
    tasks = [
        (
            str(v), threshold, clip_dur, prefer_upper,
            intro_prefix, must_prefix, must_start_sec, must_duration_sec,
            must_slowmo_factor, default_slowmo_factor,
        )
        for v in videos
    ]

    intros, musts, highlights = [], [], []
    workers = min(4, os.cpu_count() or 2)
    print(f"[ANALYZE] Escaneando {len(videos)} vídeos en paralelo ({workers} workers)...", flush=True)

    done_count = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(analyze_single_video, t) for t in tasks]
        for fut in as_completed(futures):
            done_count += 1
            v_name, entries = fut.result()
            print(f"[ANALYZE] ({done_count}/{len(videos)}) {v_name}: {len(entries)} escenas válidas", flush=True)
            for e in entries:
                if e["role"] == "INTRO":
                    intros.append(e)
                elif e["role"] == "MUST":
                    musts.append(e)
                else:
                    highlights.append(e)

    cache_path = work_dir / "all_scenes_cache.json"
    cache_path.write_text(
        json.dumps({"intros": intros, "highlights": highlights, "musts": musts}, ensure_ascii=False),
        encoding="utf-8",
    )

    filtered_hl = [
        h for h in highlights
        if h["sharpness"] >= min_sharp and min_bright <= h["brightness"] <= max_bright
    ]
    if len(filtered_hl) >= max_hl:
        highlights = filtered_hl

    selected_intros = select_intros(intros, intro_max)
    selected_highlights = select_highlights_random_unique(highlights, max_hl, min_pref_dur=min(clip_dur, 1.8))
    selected_musts = sorted(musts, key=lambda x: x["start"])

    selected = selected_intros + selected_highlights + selected_musts

    def _trim_task(pair):
        idx, item = pair
        out_name = f"{idx:02d}_{item['role']}_{Path(item['source']).stem}.mp4"
        out_path = trimmed_dir / out_name
        trim_clip(raw_dir / item["source"], out_path, item["start"], item["trim_duration"])
        item["trimmed_file"] = str(out_path.as_posix())

    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as trim_pool:
        list(trim_pool.map(_trim_task, enumerate(selected, start=1)))

    meta_path = work_dir / "scenes_meta.json"
    meta_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[ANALYZE] {len(selected)} clips seleccionados "
        f"({len(selected_intros)} INTRO, {len(selected_highlights)} HIGHLIGHT, {len(selected_musts)} MUST).",
        flush=True,
    )
    print(f"[ANALYZE] Metadatos en {meta_path}", flush=True)


if __name__ == "__main__":
    run_analyze()
