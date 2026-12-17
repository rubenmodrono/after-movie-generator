# Aftermovie Generator — Contexto y Reglas del Proyecto

## 1. Objetivo
Construir y ejecutar un pipeline modular en Python que genere un **after movie en formato vertical (9:16)** a partir de vídeos en bruto, aplicando selección inteligente de planos, cámara lenta fluida sincronizada con una pista de audio `.mp3`, estética minimalista/industrial y auditoría técnica automatizada.

## 2. Entorno de Ejecución (Restricciones Clave)
- **Sistema operativo:** Windows 11 (barebone con **GPU muy limitada**).
- **Regla de rendimiento:** En local NO ejecutar upscaling 4K pesado (`Real-ESRGAN`) ni interpolación IA pesada (`RIFE`) sobre vídeo completo. Usar el modo `draft` (`1080x1920`) con `ffmpeg_fallback` en local.
- **Aceleración IA gratuita (Fase posterior):** Los fragmentos ya recortados (`work/clips_trimmed/`) se procesarán en **Google Colab con GPU T4 gratuita** para aplicar `RIFE` (slow-motion fluido) y `Real-ESRGAN` (upscaling a 4K vertical `2160x3840`).

## 3. Estructura de Carpetas Actual
- `videos-raw/` → Vídeos fuente en bruto (`.mov`, `.mp4`). **No subir a Git.**
- `audio/` → Pista `.mp3` que acompaña al after movie (**tema tranquilito**).
- `config.yaml` → Configuración centralizada (resolución, FPS, reglas narrativas, slow-mo, tipografía).
- `src/`:
  - `audit.py` → Auditoría inicial (fuentes, FFmpeg/FFprobe) y final (`output/audit_report.md`).
  - `audio_sync.py` → Análisis de BPM y cálculo de duración ideal de plano con `librosa`.
  - `analyze.py` → Detección de escenas (`PySceneDetect`) + scoring (nitidez Laplaciana, exposición, bonus a movimiento en la mitad superior para DJs levantando brazos/bailando).
  - `slowmo.py` → Cámara lenta suave ajustada al BPM del tema (`minterpolate` en CPU local / hook RIFE para Colab).
  - `typography.py` → Subtítulos `.ass` minimalistas respetando *safe zones* de móvil (`9:16`).
  - `render.py` → Ensamblaje final, gradación de color (`eq`), integración del `.mp3` con fade-out de 2.5s y renderizado en `output/`.

## 4. Orden Narrativo Obligatorio
1. **Inicio (`INTRO` `.mov`):** Primeras escenas del after movie (felicitación de cumpleaños con tarta y velas).
2. **Continuación intro (`INTRO` `.mp4`):** Escenas inmediatamente después de los `INTRO` `.mov`.
3. **Cuerpo (`RAW`):** Mejores highlights seleccionados automáticamente. Priorizar escenas donde los **DJs aparezcan levantando los brazos o bailando**.
4. **Cierre obligatorio (`MUST`):** Escena del **B2B donde con el drop los dos DJs levantan la mano y se abrazan**. Se produce a partir del **segundo 46** y se extiende durante **10–15 segundos** (configurado en `config.yaml`: `must_start_sec: 46.0`, `must_duration_sec: 12.5`). Aplicar solo slow-mo muy suave (`0.85x`).

## 5. Estilo y Audio
- **Orientación:** Vertical `9:16` (`1080x1920` en draft / `2160x3840` en final).
- **Audio:** Tema tranquilito en `audio/`. Los cortes y el slow-mo deben fluir con el ritmo del MP3 (`beats_per_cut: 8` por defecto) sin cambios bruscos ni sensación frenética.
- **Tipografía:** Minimalista, industrial, alto contraste, respetando márgenes verticales (`safe_zone_margin_y: 220`).

## 6. Flujo de Comandos (PowerShell)
```powershell
pip install -r requirements.txt
python src/audit.py
python src/audio_sync.py
python src/analyze.py
python src/slowmo.py
python src/render.py
python src/audit.py