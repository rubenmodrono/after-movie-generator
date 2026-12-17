# Aftermovie Generator (Vertical 9:16)

Pipeline modular en Python para generar after movies verticales a partir de vídeos en bruto, con prefijos `INTRO_` y `MUST_`, slow-motion ligero en CPU (o RIFE + Real-ESRGAN 4K vía Google Colab T4) y auditoría automática.

## Uso rápido (Windows 11)

1. Coloca tus vídeos en `input/raw_videos/`.
   - Prefija con `INTRO_` el vídeo del cumpleaños/tarta.
   - Prefija con `MUST_` el vídeo obligatorio (p. ej. B2B manos arriba + abrazo).
2. Instala dependencias y ejecuta la Fase 1:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python src/audit.py
python src/audio_sync.py
python src/analyze.py
python src/slowmo.py
python src/render.py
python src/audit.py
```

## Fase 2: RIFE 60fps + Real-ESRGAN 4K en Google Colab (GPU T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rubenmodrono/after-movie-generator/blob/main/notebooks/colab_4k_rife_esrgan.ipynb)

1. Sube a tu Google Drive una carpeta `MyDrive/Aftermovie_Input/` con:
   - `clips_trimmed/` (los clips `.mp4` recortados en Fase 1)
   - `scenes_meta.json`
   - `audio/` (con la pista `.mp3`)
2. Abre [notebooks/colab_4k_rife_esrgan.ipynb](notebooks/colab_4k_rife_esrgan.ipynb) en Google Colab con entorno **GPU T4**.
3. Ejecuta las 5 celdas en orden (clona el código limpio desde GitHub, lee los clips/audio desde tu Google Drive privado, aplica **RIFE v4.26** + **Real-ESRGAN 4x** a `2160x3840` y renderiza `output/aftermovie_4k_final.mp4`).
