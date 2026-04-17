"""
app.py — Flask веб-сервер Sakura Dub.
Фичи: SSE прогресс, сохранение настроек, детальные логи по каждому шагу.
"""

import os
import sys
import json
import uuid
import threading
import time
import traceback
from pathlib import Path
from flask import (
    Flask, render_template, request, jsonify,
    Response, send_file, stream_with_context,
)
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024 * 1024  # 10 GB
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["OUTPUT_FOLDER"] = "output"
SETTINGS_FILE = "settings.json"

ALLOWED_EXTENSIONS = {"mp4", "mkv", "avi", "mov", "webm", "m4v"}

jobs: dict[str, dict] = {}
job_events: dict[str, list] = {}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["OUTPUT_FOLDER"], exist_ok=True)

DEFAULT_SETTINGS = {
    "whisper_model": "large-v3",
    "language": "",
    "ollama_model": "qwen2.5:14b",
    "hf_token": "",
    "no_tts": False,
    "bg_volume": 15,
}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ── Pages ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


# ── Settings ────────────────────────────────────────────────────────────────

@app.route("/api/settings", methods=["GET"])
def get_settings():
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as f:
                data = json.load(f)
            merged = {**DEFAULT_SETTINGS, **data}
            return jsonify(merged)
        except Exception:
            pass
    return jsonify(DEFAULT_SETTINGS)


@app.route("/api/settings", methods=["POST"])
def save_settings():
    data = request.get_json() or {}
    existing = {}
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            pass
    merged = {**existing, **data}
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    return jsonify({"ok": True})


# ── Upload ───────────────────────────────────────────────────────────────────

@app.route("/api/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return jsonify({"error": "Файл не найден в запросе"}), 400

    f = request.files["video"]
    if not f.filename:
        return jsonify({"error": "Имя файла пустое"}), 400
    if not allowed_file(f.filename):
        ext = f.filename.rsplit(".", 1)[-1] if "." in f.filename else "?"
        return jsonify({"error": f"Формат .{ext} не поддерживается. Нужен: MP4, MKV, AVI, MOV, WEBM"}), 400

    filename = secure_filename(f.filename)
    job_id = str(uuid.uuid4())[:8]
    upload_dir = Path(app.config["UPLOAD_FOLDER"]) / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    video_path = upload_dir / filename

    try:
        f.save(str(video_path))
    except Exception as e:
        return jsonify({"error": f"Ошибка сохранения файла: {e}"}), 500

    file_size = video_path.stat().st_size

    jobs[job_id] = {
        "id": job_id,
        "filename": filename,
        "video_path": str(video_path),
        "file_size": file_size,
        "status": "uploaded",
        "step": 0,
        "segments": [],
        "output_video": None,
        "output_srt": None,
    }
    job_events[job_id] = []

    return jsonify({"job_id": job_id, "filename": filename, "size": file_size})


@app.route("/api/start/<job_id>", methods=["POST"])
def start_job(job_id: str):
    if job_id not in jobs:
        return jsonify({"error": "Задача не найдена"}), 404
    if jobs[job_id].get("status") == "running":
        return jsonify({"error": "Задача уже запущена"}), 400

    config = request.get_json() or {}
    jobs[job_id]["config"] = config
    jobs[job_id]["status"] = "running"

    thread = threading.Thread(target=_run_pipeline, args=(job_id,), daemon=True)
    thread.start()
    return jsonify({"status": "started"})


@app.route("/api/status/<job_id>")
def get_status(job_id: str):
    if job_id not in jobs:
        return jsonify({"error": "Не найдено"}), 404
    job = {k: v for k, v in jobs[job_id].items() if k != "segments"}
    return jsonify(job)


@app.route("/api/segments/<job_id>")
def get_segments(job_id: str):
    if job_id not in jobs:
        return jsonify({"error": "Не найдено"}), 404
    return jsonify({"segments": jobs[job_id].get("segments", [])})


@app.route("/api/download/<job_id>/<file_type>")
def download(job_id: str, file_type: str):
    if job_id not in jobs:
        return jsonify({"error": "Не найдено"}), 404
    job = jobs[job_id]
    path = job.get("output_video") if file_type == "video" else job.get("output_srt")
    if not path or not os.path.exists(path):
        return jsonify({"error": "Файл ещё не готов"}), 404
    return send_file(path, as_attachment=True)


# ── Debug / diagnostics ──────────────────────────────────────────────────────

@app.route("/api/debug")
def debug_info():
    import subprocess as sp
    info = {}

    # PyTorch / CUDA
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            info["gpu_name"]     = torch.cuda.get_device_name(0)
            cap                  = torch.cuda.get_device_capability(0)
            info["compute_cap"]  = f"{cap[0]}.{cap[1]}"
            info["cuda_version"] = torch.version.cuda
            free, total          = torch.cuda.mem_get_info(0)
            info["vram_free"]    = round(free  / 1024**3, 1)
            info["vram_total"]   = round(total / 1024**3, 1)
    except Exception as e:
        info["cuda"] = False
        info["torch_error"] = str(e)

    # Dependencies
    deps = {}
    for pkg in ["faster_whisper","TTS","pyannote","pydub","soundfile","flask","requests"]:
        try:
            import importlib.metadata as _meta
            deps[pkg] = _meta.version(pkg.replace("_","-"))
        except Exception:
            try:
                mod = __import__(pkg.replace("-","_"))
                deps[pkg] = getattr(mod, "__version__", "установлен")
            except ImportError:
                deps[pkg] = None
    info["deps"] = deps

    # Ollama
    try:
        import requests as rq
        r = rq.get("http://localhost:11434/api/tags", timeout=4)
        models = [m["name"] for m in r.json().get("models", [])]
        info["ollama_ok"]     = True
        info["ollama_models"] = models
    except Exception as e:
        info["ollama_ok"]    = False
        info["ollama_error"] = str(e)

    # ffmpeg
    try:
        res = sp.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=5)
        first_line = res.stdout.split("\n")[0] if res.stdout else ""
        info["ffmpeg_ok"]      = res.returncode == 0
        info["ffmpeg_version"] = first_line[:60] if first_line else "—"
    except Exception as e:
        info["ffmpeg_ok"]    = False
        info["ffmpeg_error"] = str(e)

    return jsonify(info)




@app.route("/api/history")
def get_history():
    """Возвращает список всех задач из папки output."""
    history = []
    output_dir = Path(app.config["OUTPUT_FOLDER"])
    for job_dir in sorted(output_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not job_dir.is_dir():
            continue
        project_file = job_dir / "project.json"
        job_id = job_dir.name

        # Берём из памяти если есть
        if job_id in jobs:
            job = jobs[job_id]
            history.append({
                "id": job_id,
                "filename": job.get("filename", "—"),
                "status": job.get("status", "unknown"),
                "segments_count": len(job.get("segments", [])),
                "has_video": bool(job.get("output_video")),
                "has_srt": bool(job.get("output_srt")),
                "created": job_dir.stat().st_mtime,
            })
        elif project_file.exists():
            try:
                with open(project_file, encoding="utf-8") as f:
                    segs = json.load(f)
                video_files = list(job_dir.glob("*_RU.mp4"))
                srt_files   = list(job_dir.glob("*.srt"))
                # Восстанавливаем задачу в память
                video_path = None
                upload_dir = Path(app.config["UPLOAD_FOLDER"]) / job_id
                if upload_dir.exists():
                    vids = list(upload_dir.glob("*"))
                    video_path = str(vids[0]) if vids else None

                jobs[job_id] = {
                    "id": job_id,
                    "filename": video_files[0].name.replace("_RU.mp4","") if video_files else job_id,
                    "video_path": video_path,
                    "status": "done",
                    "step": 6,
                    "segments": [
                        {
                            "start": s.get("start", 0),
                            "end": s.get("end", 0),
                            "original": s.get("original_text", ""),
                            "translated": s.get("translated_text", ""),
                            "speaker": s.get("speaker", "SPEAKER_00"),
                            "confidence": s.get("confidence", 1.0),
                            "audio_file": s.get("audio_file"),
                        }
                        for s in segs
                    ],
                    "output_video": str(video_files[0]) if video_files else None,
                    "output_srt":   str(srt_files[0])   if srt_files   else None,
                }
                job_events.setdefault(job_id, [])

                history.append({
                    "id": job_id,
                    "filename": jobs[job_id]["filename"],
                    "status": "done",
                    "segments_count": len(segs),
                    "has_video": bool(video_files),
                    "has_srt":   bool(srt_files),
                    "created": job_dir.stat().st_mtime,
                })
            except Exception:
                pass

    return jsonify({"history": history})


# ── Segment editing ───────────────────────────────────────────────────────────

@app.route("/api/segment/<job_id>/<int:seg_idx>", methods=["PATCH"])
def update_segment(job_id: str, seg_idx: int):
    """Обновляет перевод одного сегмента."""
    if job_id not in jobs:
        return jsonify({"error": "Задача не найдена"}), 404

    data = request.get_json() or {}
    segments = jobs[job_id].get("segments", [])
    if seg_idx >= len(segments):
        return jsonify({"error": "Сегмент не найден"}), 404

    if "translated" in data:
        segments[seg_idx]["translated"] = data["translated"]

    return jsonify({"ok": True, "segment": segments[seg_idx]})


@app.route("/api/resynth/<job_id>/<int:seg_idx>", methods=["POST"])
def resynth_segment(job_id: str, seg_idx: int):
    """Пересинтезирует озвучку одного отредактированного сегмента."""
    if job_id not in jobs:
        return jsonify({"error": "Задача не найдена"}), 404

    job = jobs[job_id]
    segments = job.get("segments", [])
    if seg_idx >= len(segments):
        return jsonify({"error": "Сегмент не найден"}), 404

    seg_data = segments[seg_idx]
    text = seg_data.get("translated", "")
    speaker = seg_data.get("speaker", "SPEAKER_00")
    if not text:
        return jsonify({"error": "Нет текста для синтеза"}), 400

    try:
        from pipeline.transcriber import Segment
        from pipeline.voice_cloner import VoiceCloner

        output_dir = Path(app.config["OUTPUT_FOLDER"]) / job_id
        voices_dir = output_dir / "voices"

        # Ищем сэмпл для спикера
        tmp_dir = output_dir / "tmp" / "samples"
        sample_path = None
        if tmp_dir.exists():
            for p in tmp_dir.glob(f"*{speaker}*"):
                sample_path = str(p)
                break

        cloner = VoiceCloner(output_dir=str(voices_dir))
        if sample_path:
            cloner.preload_speaker(speaker, sample_path)

        out_file = str(voices_dir / f"seg_{seg_idx:04d}_edit.wav")
        voices_dir.mkdir(parents=True, exist_ok=True)

        if speaker in cloner._cache:
            cloner.synthesize(text, speaker, out_file)
        else:
            # fallback без клонирования
            cloner.tts.tts_to_file(text=text, language="ru", file_path=out_file)

        segments[seg_idx]["audio_file"] = out_file
        return jsonify({"ok": True, "audio_url": f"/api/audio/{job_id}/{seg_idx}"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Audio preview ─────────────────────────────────────────────────────────────

@app.route("/api/audio/<job_id>/<int:seg_idx>")
def get_segment_audio(job_id: str, seg_idx: int):
    """Отдаёт WAV файл синтезированной реплики для прослушки."""
    if job_id not in jobs:
        return jsonify({"error": "Не найдено"}), 404

    segments = jobs[job_id].get("segments", [])
    if seg_idx >= len(segments):
        return jsonify({"error": "Нет сегмента"}), 404

    audio_file = segments[seg_idx].get("audio_file")
    if not audio_file or not os.path.exists(audio_file):
        return jsonify({"error": "Аудио ещё не синтезировано"}), 404

    return send_file(audio_file, mimetype="audio/wav")


# ── Speaker volumes ───────────────────────────────────────────────────────────

@app.route("/api/rebuild/<job_id>", methods=["POST"])
def rebuild_video(job_id: str):
    """Пересобирает финальное видео с новыми настройками громкости."""
    if job_id not in jobs:
        return jsonify({"error": "Задача не найдена"}), 404

    job = jobs[job_id]
    data = request.get_json() or {}
    speaker_volumes = data.get("speaker_volumes", {})  # {"SPEAKER_00": 1.0, "SPEAKER_01": 0.8}
    bg_volume = data.get("bg_volume", 0.15)

    def _rebuild():
        try:
            from pipeline.assembler import Assembler
            from pipeline.transcriber import Segment

            output_dir = Path(app.config["OUTPUT_FOLDER"]) / job_id
            tmp_dir    = output_dir / "tmp"
            stem       = Path(job.get("video_path", "video.mp4")).stem

            audio_hq = str(next(tmp_dir.glob("*_hq.wav"), None) or "")
            if not audio_hq or not os.path.exists(audio_hq):
                _push_event(job_id, "rebuild_error", {"message": "Исходный HQ аудиофайл не найден"})
                return

            # Конвертируем сегменты обратно в объекты
            segs = []
            for s in job.get("segments", []):
                seg = Segment(
                    start=s["start"], end=s["end"],
                    text=s.get("original", ""),
                    original_text=s.get("original", ""),
                    translated_text=s.get("translated", ""),
                    speaker=s.get("speaker", "SPEAKER_00"),
                    audio_file=s.get("audio_file"),
                )
                segs.append(seg)

            assembler = Assembler(str(output_dir))
            dubbed_audio = output_dir / f"{stem}_dubbed_v2.wav"

            # Применяем индивидуальные громкости
            assembler.build_dubbed_audio(
                audio_hq, segs, str(dubbed_audio),
                bg_volume=bg_volume,
                speaker_volumes=speaker_volumes,
            )

            final_video = output_dir / f"{stem}_RU_v2.mp4"
            assembler.combine_video_audio(
                job.get("video_path", ""), str(dubbed_audio), str(final_video)
            )
            job["output_video"] = str(final_video)
            _push_event(job_id, "rebuild_done", {"filename": final_video.name})

        except Exception as e:
            _push_event(job_id, "rebuild_error", {"message": str(e)})

    threading.Thread(target=_rebuild, daemon=True).start()
    return jsonify({"status": "rebuilding"})


# ── SSE ──────────────────────────────────────────────────────────────────────

@app.route("/api/events/<job_id>")
def events(job_id: str):
    def generate():
        sent_idx = 0
        while True:
            evs = job_events.get(job_id, [])
            while sent_idx < len(evs):
                yield evs[sent_idx]
                sent_idx += 1
            if jobs.get(job_id, {}).get("status") in ("done", "error"):
                break
            time.sleep(0.15)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Pipeline ─────────────────────────────────────────────────────────────────

def _push_event(job_id: str, event_type: str, data: dict):
    payload = f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
    job_events.setdefault(job_id, []).append(payload)


def _run_pipeline(job_id: str):
    job = jobs[job_id]
    cfg = job.get("config", {})
    video_path = job["video_path"]
    stem = Path(video_path).stem

    output_dir = Path(app.config["OUTPUT_FOLDER"]) / job_id
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)

    base_dir = Path(__file__).parent
    if str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))

    def log(msg: str, level: str = "info"):
        print(f"[{job_id}] [{level.upper()}] {msg}")
        _push_event(job_id, "log", {"msg": msg, "level": level})

    def step(n: int, name: str, detail: str = ""):
        job["step"] = n
        _push_event(job_id, "step", {"step": n, "total": 6, "name": name, "detail": detail})
        log(f"── Шаг {n}/6: {name}" + (f" ({detail})" if detail else ""))

    def progress(current: int, total: int, phase: str):
        _push_event(job_id, "progress", {"current": current, "total": total, "phase": phase})

    try:
        from pipeline import (
            extract_audio, extract_audio_hq,
            Transcriber, Diarizer, extract_speaker_samples,
            Translator, VoiceCloner, Assembler,
        )

        # ── 1. Аудио ────────────────────────────────────────────────────
        step(1, "Извлечение аудио", Path(video_path).name)
        log(f"Файл: {video_path}")
        log(f"Размер: {Path(video_path).stat().st_size / 1024 / 1024:.1f} MB")

        try:
            log("ffmpeg → 16kHz mono WAV (для Whisper)...")
            audio_16k = extract_audio(video_path, str(tmp_dir))
            log(f"  Сохранён: {Path(audio_16k).name} ({Path(audio_16k).stat().st_size // 1024} KB)")

            log("ffmpeg → 44kHz stereo WAV (для клонирования голосов)...")
            audio_hq = extract_audio_hq(video_path, str(tmp_dir))
            log(f"  Сохранён: {Path(audio_hq).name} ({Path(audio_hq).stat().st_size // 1024 // 1024} MB)")
            log("✓ Аудио извлечено успешно", "success")
        except Exception as e:
            raise RuntimeError(
                f"[Шаг 1] Не удалось извлечь аудио.\n"
                f"Ошибка: {e}\n\n"
                f"Проверь:\n"
                f"  1. ffmpeg установлен и доступен в PATH\n"
                f"     (проверь: ffmpeg -version в терминале)\n"
                f"  2. Видеофайл не повреждён\n"
                f"  3. Есть место на диске"
            )

        # ── 2. Транскрипция ──────────────────────────────────────────────
        whisper_model = cfg.get("whisper_model", "large-v3")
        language = cfg.get("language") or None
        step(2, "Транскрипция", f"Whisper {whisper_model}")
        log(f"Модель: {whisper_model} | Язык: {language or 'авто'}")

        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            log(f"Устройство: {device.upper()}")
            if device == "cuda":
                log(f"GPU: {torch.cuda.get_device_name(0)}")
                free_vram, total_vram = torch.cuda.mem_get_info()
                log(f"VRAM: {free_vram/1024**3:.1f} GB свободно / {total_vram/1024**3:.1f} GB всего")
        except Exception:
            device = "cpu"

        try:
            log("Загружаю модель Whisper (первый запуск — скачивает ~3GB из интернета)...")
            log("Прогресс скачки будет отображаться ниже каждые несколько секунд...", "info")

            # Перехватываем прогресс скачки через huggingface_hub
            import threading as _threading
            import huggingface_hub.file_download as _hf_dl
            _orig_http_get = _hf_dl.http_get

            def _patched_http_get(url, temp_file, *args, **kwargs):
                # Показываем что начали качать этот файл
                fname = url.split("/")[-1].split("?")[0]
                log(f"  Скачиваю: {fname}")
                result = _orig_http_get(url, temp_file, *args, **kwargs)
                size_mb = temp_file.tell() / 1024 / 1024 if hasattr(temp_file, 'tell') else 0
                if size_mb > 1:
                    log(f"  ✓ {fname} ({size_mb:.0f} MB)", "success")
                return result

            try:
                _hf_dl.http_get = _patched_http_get
            except Exception:
                pass

            # Также логируем через стандартный logging модуль
            import logging as _logging
            class _WhisperDownloadHandler(_logging.Handler):
                def emit(self, record):
                    msg = record.getMessage()
                    # Фильтруем интересные сообщения о загрузке
                    if any(k in msg.lower() for k in ["download", "fetching", "model", "mb", "gb", "%"]):
                        log(f"  [huggingface] {msg}", "info")

            _dl_handler = _WhisperDownloadHandler()
            _dl_logger = _logging.getLogger("huggingface_hub")
            _dl_logger.addHandler(_dl_handler)
            _dl_logger.setLevel(_logging.INFO)

            # Запускаем загрузку в отдельном потоке чтобы можно было пинговать прогресс
            _model_result = [None]
            _model_error  = [None]
            def _load_model():
                try:
                    _model_result[0] = Transcriber(model_size=whisper_model, device=device, language=language)
                except Exception as e:
                    _model_error[0] = e

            _t = _threading.Thread(target=_load_model, daemon=True)
            _t.start()

            # Пока качается — каждые 5 секунд проверяем кэш и пишем размер
            import glob as _glob
            cache_dir = os.path.expanduser("~/.cache/whisper")
            _dots = 0
            while _t.is_alive():
                _t.join(timeout=5)
                if _t.is_alive():
                    # Считаем сколько уже скачано
                    total_cached = sum(
                        os.path.getsize(f) for f in _glob.glob(os.path.join(cache_dir, "**", "*"), recursive=True)
                        if os.path.isfile(f)
                    )
                    mb = total_cached / 1024 / 1024
                    _dots += 1
                    dots = "." * (_dots % 4 + 1)
                    if mb > 10:
                        log(f"  Скачано: {mb:.0f} MB {dots} (large-v3 ≈ 3000 MB)", "info")
                    else:
                        log(f"  Инициализация модели{dots}", "info")

            # Убираем хендлер
            _dl_logger.removeHandler(_dl_handler)
            try:
                _hf_dl.http_get = _orig_http_get
            except Exception:
                pass

            if _model_error[0]:
                raise _model_error[0]
            transcriber = _model_result[0]
            log(f"Модель загружена | compute_type: {transcriber.compute_type}", "success")
        except Exception as e:
            raise RuntimeError(
                f"[Шаг 2] Не удалось загрузить Whisper {whisper_model}.\n"
                f"Ошибка: {e}\n\n"
                f"Проверь:\n"
                f"  1. Достаточно VRAM:\n"
                f"     • large-v3 → нужно ~6 GB VRAM\n"
                f"     • medium   → ~3 GB\n"
                f"     • small    → ~2 GB\n"
                f"  2. Интернет для первого скачивания модели\n"
                f"  3. faster-whisper установлен: pip install faster-whisper"
            )

        log("Запускаю транскрипцию (beam_size=10, word timestamps, VAD)...")
        try:
            segments = transcriber.transcribe(
                audio_16k,
                progress_cb=lambda c, t, p: progress(c, t, f"Транскрипция {c}/{t}"),
            )
        except Exception as e:
            raise RuntimeError(
                f"[Шаг 2] Ошибка при транскрипции аудио.\n"
                f"Ошибка: {e}\n\n"
                f"Проверь:\n"
                f"  1. Аудиофайл не повреждён: {audio_16k}\n"
                f"  2. Достаточно VRAM — попробуй модель 'medium'\n"
                f"  3. CUDA out of memory — перезапусти сервер"
            )

        log(f"✓ Распознано {len(segments)} реплик", "success")
        if segments:
            log(f"Первая: [{segments[0].start:.1f}s] {segments[0].text[:70]}")
            log(f"Последняя: [{segments[-1].start:.1f}s] {segments[-1].text[:70]}")
            low_conf = sum(1 for s in segments if s.confidence < 0.4)
            if low_conf:
                log(f"⚠ {low_conf} реплик с низкой уверенностью (< 40%)", "warn")

        # ── 3. Диаризация ────────────────────────────────────────────────
        step(3, "Разделение спикеров", "pyannote.audio")
        speaker_samples = {}
        hf_token = cfg.get("hf_token") or os.environ.get("HF_TOKEN")

        if hf_token:
            log("HF токен найден, загружаю pyannote...")
            try:
                diarizer = Diarizer(hf_token=hf_token)
                log("Модель диаризации загружена", "success")

                log("Анализирую спикеров...")
                speaker_map = diarizer.diarize(audio_16k)
                spks = list(speaker_map.keys())
                log(f"Найдено спикеров: {len(spks)} — {spks}")

                segments = diarizer.assign_speakers(segments, speaker_map)
                from collections import Counter
                counts = Counter(s.speaker for s in segments)
                for spk, cnt in sorted(counts.items()):
                    log(f"  {spk}: {cnt} реплик")

                log("Вырезаю голосовые сэмплы...")
                samples_dir = tmp_dir / "samples"
                speaker_samples = extract_speaker_samples(audio_hq, speaker_map, str(samples_dir))
                for spk, spath in speaker_samples.items():
                    log(f"  Сэмпл {spk}: {Path(spath).name}")

                log(f"✓ Готово: {len(speaker_samples)} голосовых профилей", "success")
            except Exception as e:
                tb_short = traceback.format_exc().split("\n")[-3]
                log(f"⚠ Диаризация упала: {e}", "warn")
                log(f"  → {tb_short}", "warn")
                log("Продолжаю без разделения спикеров", "warn")
                for seg in segments:
                    seg.speaker = "SPEAKER_00"
        else:
            log("HF токен не указан — диаризация пропущена", "warn")
            log("Для разных голосов персонажей нужно добавить токен HuggingFace", "warn")
            for seg in segments:
                seg.speaker = "SPEAKER_00"

        # ── 4. Перевод ───────────────────────────────────────────────────
        ollama_model = cfg.get("ollama_model", "qwen2.5:14b")
        step(4, "Перевод", f"Ollama {ollama_model}")
        log(f"Модель: {ollama_model} | Реплик: {len(segments)}")

        try:
            import requests as req_lib
            r = req_lib.get("http://localhost:11434/api/tags", timeout=5)
            available = [m["name"] for m in r.json().get("models", [])]
            log(f"Ollama активна | Модели: {available}")
            if not any(ollama_model.split(":")[0] in m for m in available):
                log(f"⚠ Модель '{ollama_model}' не найдена в Ollama!", "warn")
                log(f"  Запусти в терминале: ollama pull {ollama_model}", "warn")
        except Exception as conn_e:
            log(f"⚠ Не удалось подключиться к Ollama: {conn_e}", "warn")
            log("  Убедись что запущено: ollama serve", "warn")

        try:
            translator = Translator(model=ollama_model, batch_size=8)
        except Exception as e:
            raise RuntimeError(f"[Шаг 4] Инициализация переводчика: {e}")

        log("Перевожу батчами по 8 реплик с контекстом...")
        try:
            segments = translator.translate_segments(
                segments,
                progress_cb=lambda c, t, p: progress(c, t, f"Перевод {c}/{t}"),
            )
        except Exception as e:
            raise RuntimeError(
                f"[Шаг 4] Ошибка перевода.\n"
                f"Ошибка: {e}\n\n"
                f"Проверь:\n"
                f"  1. Ollama запущена: ollama serve\n"
                f"  2. Модель скачана: ollama pull {ollama_model}\n"
                f"  3. Попробуй более лёгкую модель: llama3.1:8b"
            )

        ok = sum(1 for s in segments if s.translated_text)
        log(f"✓ {ok}/{len(segments)} переведено", "success")
        if segments:
            ex = next((s for s in segments if s.translated_text), None)
            if ex:
                log(f"Пример: «{ex.original_text[:40]}» → «{ex.translated_text[:40]}»")

        # Отправляем на фронт
        segs_data = [
            {
                "start": s.start, "end": s.end,
                "original": s.original_text,
                "translated": s.translated_text,
                "speaker": s.speaker or "SPEAKER_00",
                "confidence": round(s.confidence, 2),
            }
            for s in segments
        ]
        job["segments"] = segs_data
        _push_event(job_id, "segments", {"segments": segs_data})

        assembler = Assembler(str(output_dir))
        try:
            srt_path = output_dir / f"{stem}_ru.srt"
            assembler.export_subtitles(segments, str(srt_path))
            job["output_srt"] = str(srt_path)
            _push_event(job_id, "srt_ready", {})
            log(f"SRT сохранён: {srt_path.name}")
        except Exception as e:
            log(f"⚠ Субтитры не сохранились: {e}", "warn")

        # ── 5. Синтез ────────────────────────────────────────────────────
        no_tts = cfg.get("no_tts", False)
        if not no_tts:
            step(5, "Синтез голосов", "XTTS v2")
            log("Загружаю XTTS v2 (первый раз → ~2GB скачивается)...")

            try:
                voices_dir = output_dir / "voices"
                cloner = VoiceCloner(output_dir=str(voices_dir))
                log("XTTS v2 готов", "success")
            except Exception as e:
                raise RuntimeError(
                    f"[Шаг 5] Не удалось загрузить XTTS v2.\n"
                    f"Ошибка: {e}\n\n"
                    f"Проверь:\n"
                    f"  1. Установлен TTS: pip install TTS\n"
                    f"  2. Достаточно VRAM (~4 GB)\n"
                    f"  3. Интернет для скачивания модели"
                )

            if speaker_samples:
                log(f"Клонирую {len(speaker_samples)} голосов персонажей")
            else:
                log("Голосовых сэмплов нет — дефолтный голос XTTS", "warn")

            log(f"Синтез {len(segments)} реплик на русском...")
            try:
                segments = cloner.synthesize_all(
                    segments, speaker_samples,
                    progress_cb=lambda c, t, p: progress(c, t, f"TTS {c}/{t}"),
                )
            except Exception as e:
                raise RuntimeError(
                    f"[Шаг 5] Ошибка синтеза речи.\n"
                    f"Ошибка: {e}\n\n"
                    f"Проверь:\n"
                    f"  1. CUDA out of memory — перезапусти app.py\n"
                    f"  2. Повреждённый голосовой сэмпл\n"
                    f"  3. Пустой перевод одной из реплик"
                )

            ok_tts = sum(1 for s in segments if s.audio_file)
            fail_tts = len(segments) - ok_tts
            log(f"✓ {ok_tts}/{len(segments)} реплик озвучено", "success")
            if fail_tts:
                log(f"⚠ {fail_tts} реплик не синтезировалось (см. выше)", "warn")

            # ── 6. Сборка ────────────────────────────────────────────────
            step(6, "Сборка видео", "ffmpeg")
            bg_vol = cfg.get("bg_volume", 15) / 100
            log(f"Громкость фона: {int(bg_vol * 100)}%")
            log("Собираю финальную аудиодорожку...")

            try:
                dubbed_audio = output_dir / f"{stem}_dubbed.wav"
                assembler.build_dubbed_audio(audio_hq, segments, str(dubbed_audio), bg_volume=bg_vol)
                log(f"Аудио собрано: {dubbed_audio.name}")

                log("Объединяю с видео через ffmpeg...")
                final_video = output_dir / f"{stem}_RU.mp4"
                assembler.combine_video_audio(video_path, str(dubbed_audio), str(final_video))
                size_mb = final_video.stat().st_size / 1024 / 1024
                log(f"✓ Видео готово: {final_video.name} ({size_mb:.1f} MB)", "success")
                job["output_video"] = str(final_video)
            except Exception as e:
                raise RuntimeError(
                    f"[Шаг 6] Ошибка сборки видео.\n"
                    f"Ошибка: {e}\n\n"
                    f"Проверь:\n"
                    f"  1. ffmpeg в PATH\n"
                    f"  2. Достаточно места на диске\n"
                    f"  3. Промежуточные файлы в {output_dir}"
                )
        else:
            step(6, "Готово", "только субтитры")
            log("Синтез пропущен — режим субтитров", "warn")

        try:
            assembler.save_project(segments, str(output_dir / "project.json"))
        except Exception:
            pass

        job["status"] = "done"
        _push_event(job_id, "done", {
            "has_video": not no_tts,
            "has_srt": True,
            "segments_count": len(segments),
        })
        log(f"🎌 Готово! {len(segments)} реплик обработано.", "success")

    except Exception as e:
        tb = traceback.format_exc()
        log("━━━ ОШИБКА ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━", "error")
        for line in str(e).split("\n"):
            if line.strip():
                log(line, "error")
        log("━━━ ПОЛНЫЙ TRACEBACK ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━", "error")
        for line in tb.strip().split("\n"):
            if line.strip():
                log(line, "error")
        log("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━", "error")
        job["status"] = "error"
        job["error"] = str(e)
        _push_event(job_id, "error", {"message": str(e)})


if __name__ == "__main__":
    print("=" * 50)
    print("  Sakura Dub — запускаю сервер")
    print("  http://localhost:5000")
    print("=" * 50)
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
