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
python src/analyze.py
python src/slowmo.py
python src/render.py
python src/audit.py
```
