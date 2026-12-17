from pathlib import Path
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_ass(config_path: str = "config.yaml", total_duration: float = 30.0) -> Path:
    cfg = load_config(config_path)
    is_final = cfg["project"]["mode"] == "final"
    w, h = cfg["video"]["final_resolution"] if is_final else cfg["video"]["draft_resolution"]
    fsize = int(cfg["typography"]["font_size_final"] if is_final else cfg["typography"]["font_size_draft"])
    sub_size = int(fsize * 0.72)
    font_name = cfg["typography"].get("font_name", "Georgia")

    title = cfg["typography"]["intro_title"]
    subtitle = cfg["typography"]["intro_subtitle"]
    outro = cfg["typography"]["outro_title"]
    outro_sub = cfg["typography"].get("outro_subtitle", "")

    def fmt_time(sec: float) -> str:
        hrs = int(sec // 3600)
        mins = int((sec % 3600) // 60)
        s = sec % 60
        return f"{hrs}:{mins:02d}:{s:05.2f}"

    intro_start = 0.4
    intro_end = min(5.5, max(2.5, total_duration * 0.25))
    out_start = max(0.0, total_duration - 5.5)
    out_end = max(out_start + 1.0, total_duration - 0.2)

    intro_text = f"{{\\fad(600,700)}}{title}"
    if subtitle:
        intro_text += f"\\N{{\\fs{sub_size}\\b0\\i1\\c&H00E6E6E6&}}{subtitle}"

    outro_text = f"{{\\fad(600,800)}}{outro}"
    if outro_sub:
        outro_text += f"\\N{{\\fs{sub_size}\\b0\\i1\\c&H00E6E6E6&}}{outro_sub}"

    outline_w = 6 if is_final else 3
    shadow_w = 3 if is_final else 2

    ass = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Center,{font_name},{fsize},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,2,0,1,{outline_w},{shadow_w},5,60,60,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,{fmt_time(intro_start)},{fmt_time(intro_end)},Center,,0,0,0,,{intro_text}
Dialogue: 0,{fmt_time(out_start)},{fmt_time(out_end)},Center,,0,0,0,,{outro_text}
"""
    ass_path = Path(cfg["paths"]["work_dir"]) / "titles.ass"
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(ass, encoding="utf-8")
    return ass_path
