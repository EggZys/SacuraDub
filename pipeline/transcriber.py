"""
transcriber.py — транскрипция через faster-whisper с максимальной точностью.

Настройки заточены под аниме:
- large-v3 модель
- beam_size=10 (больше гипотез = точнее)
- best_of=5
- температурный fallback для сложных мест
- агрессивный VAD чтобы не резать фразы
- word-level timestamps для точных границ реплик
- hallucination_silence_threshold — убирает галлюцинации в тишине
"""

from faster_whisper import WhisperModel
from dataclasses import dataclass, field
from typing import List, Optional
import os
import re


def _detect_compute_type(device: str) -> str:
    """
    Автоматически выбирает compute_type под железо.
    float16 — только если CUDA поддерживает (Volta+ / RTX).
    int8_float16 — fallback для старых NVIDIA карт.
    int8 — для CPU или AMD.
    """
    if device == "cuda":
        try:
            import torch
            if not torch.cuda.is_available():
                return "int8"
            # Compute capability 7.0+ (Volta, Turing, Ampere, Ada) → float16
            cap = torch.cuda.get_device_capability()
            major = cap[0]
            name = torch.cuda.get_device_name()
            print(f"[Transcriber] GPU: {name}, compute capability: {major}.{cap[1]}")
            if major >= 7:
                return "float16"
            else:
                # Pascal (6.x) и старше — float16 медленный, int8 лучше
                print(f"[Transcriber] GPU старше Volta — использую int8_float16")
                return "int8_float16"
        except Exception as e:
            print(f"[Transcriber] Не удалось определить GPU: {e} — fallback int8")
            return "int8"
    return "int8"


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    original_text: str = ""
    translated_text: str = ""
    audio_file: Optional[str] = None
    confidence: float = 1.0


# Список типичных галлюцинаций Whisper (особенно на тихих местах)
HALLUCINATION_PATTERNS = [
    r"^(ご視聴ありがとうございました|字幕|subtitle|subtitles?|translated by|translation|encodé par).*",
    r"^(thank you for watching|thanks for watching|please subscribe).*",
    r"^\[.*\]$",           # типа [музыка] [смех] и т.д.
    r"^♪.*♪$",            # строки только с музыкой
    r"^【.*】$",
    r"^…+$",
    r"^[.。、，,\s]+$",
]

def _is_hallucination(text: str) -> bool:
    text = text.strip()
    if len(text) < 2:
        return True
    for pattern in HALLUCINATION_PATTERNS:
        if re.match(pattern, text, re.IGNORECASE):
            return True
    return False


class Transcriber:
    def __init__(
        self,
        model_size: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "auto",   # "auto" = автоопределение
        language: Optional[str] = None,
    ):
        # Автоопределение compute_type если не задан явно
        if compute_type == "auto":
            compute_type = _detect_compute_type(device)

        print(f"[Transcriber] Загрузка {model_size} | device={device} | compute={compute_type}...")
        try:
            self.model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                download_root=os.path.expanduser("~/.cache/whisper"),
                cpu_threads=0 if device == "cuda" else 8,
                num_workers=1,
            )
        except ValueError as e:
            # Финальный fallback: если float16 не работает — пробуем int8
            if "float16" in str(e):
                print(f"[Transcriber] {compute_type} не поддерживается, fallback → int8")
                self.model = WhisperModel(
                    model_size,
                    device=device,
                    compute_type="int8",
                    download_root=os.path.expanduser("~/.cache/whisper"),
                    cpu_threads=0 if device == "cuda" else 8,
                    num_workers=1,
                )
                compute_type = "int8"
            else:
                raise
        self.language = language
        self.compute_type = compute_type
        print(f"[Transcriber] Готово. Итоговый compute_type: {compute_type}")

    def transcribe(self, audio_path: str, progress_cb=None) -> List[Segment]:
        print(f"[Transcriber] Транскрипция: {audio_path}")

        log_func = print  # будет переопределён ниже если передан

        TRANSCRIBE_PARAMS = dict(
            language=self.language,
            beam_size=10,
            best_of=5,
            patience=2.0,
            temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            word_timestamps=True,
            prepend_punctuations="\"'¿([{-",
            append_punctuations="\"'.。,，!?:；：!?、)",
            vad_filter=True,
            vad_parameters={
                "threshold": 0.3,
                "min_speech_duration_ms": 200,
                "max_speech_duration_s": 30,
                "min_silence_duration_ms": 800,
                "speech_pad_ms": 400,
            },
            condition_on_previous_text=True,
            initial_prompt=(
                "このアニメの字幕です。キャラクターの会話を正確に転写してください。"
                if self.language == "ja" else
                "This is an anime transcript. Please accurately transcribe all dialogue."
            ),
            without_timestamps=False,
        )

        # Некоторые параметры появились в более новых версиях faster-whisper.
        # Пробуем добавить их, при TypeError — молча убираем.
        OPTIONAL_PARAMS = ["hallucination_silence_threshold"]
        optional_vals   = {"hallucination_silence_threshold": 2.0}

        def _try_transcribe(params):
            return self.model.transcribe(audio_path, **params)

        # Сначала с опциональными параметрами
        try:
            full_params = {**TRANSCRIBE_PARAMS, **optional_vals}
            segments_iter, info = _try_transcribe(full_params)
        except TypeError as e:
            bad_key = str(e).split("'")[1] if "'" in str(e) else ""
            print(f"[Transcriber] Параметр '{bad_key}' не поддерживается версией faster-whisper, пропускаю")
            # Убираем все опциональные и пробуем снова
            try:
                segments_iter, info = _try_transcribe(TRANSCRIBE_PARAMS)
            except TypeError as e2:
                # Последний fallback — только обязательные параметры
                bad2 = str(e2).split("'")[1] if "'" in str(e2) else ""
                print(f"[Transcriber] Параметр '{bad2}' тоже не поддерживается, минимальный режим")
                minimal = dict(
                    language=self.language,
                    beam_size=5,
                    word_timestamps=True,
                    vad_filter=True,
                    condition_on_previous_text=True,
                )
                segments_iter, info = _try_transcribe(minimal)

        lang = info.language
        lang_prob = info.language_probability
        print(f"[Transcriber] Язык: {lang} ({lang_prob:.1%})")

        segments = []
        raw_list = list(segments_iter)
        total = len(raw_list)

        for i, seg in enumerate(raw_list):
            text = seg.text.strip()

            # фильтруем галлюцинации
            if _is_hallucination(text):
                continue

            # уточняем границы по word timestamps если доступны
            start, end = seg.start, seg.end
            if seg.words:
                # берём реальные границы слов (не сегмента)
                word_starts = [w.start for w in seg.words if w.word.strip()]
                word_ends   = [w.end   for w in seg.words if w.word.strip()]
                if word_starts and word_ends:
                    start = word_starts[0]
                    end   = word_ends[-1]
                    # небольшой паддинг чтобы не обрезать
                    start = max(0, start - 0.05)
                    end   = end + 0.05

            # avg_logprob как прокси для уверенности
            confidence = float(getattr(seg, 'avg_logprob', -0.5))
            confidence = max(0.0, min(1.0, (confidence + 1.0)))

            s = Segment(
                start=start,
                end=end,
                text=text,
                original_text=text,
                confidence=confidence,
            )
            segments.append(s)

            if progress_cb:
                progress_cb(i + 1, total, "transcribe")

        # мёрдж слишком коротких сегментов (< 0.5s) с соседями
        segments = _merge_short_segments(segments, min_duration=0.5)

        print(f"[Transcriber] {len(segments)} реплик (после фильтрации).")
        return segments


def _merge_short_segments(segments: List[Segment], min_duration: float = 0.5) -> List[Segment]:
    """Объединяет слишком короткие сегменты с предыдущим."""
    if not segments:
        return segments

    result = []
    for seg in segments:
        duration = seg.end - seg.start
        if result and duration < min_duration:
            prev = result[-1]
            # мёрдж: расширяем предыдущий
            prev.end = seg.end
            prev.text = prev.text.rstrip() + " " + seg.text.lstrip()
            prev.original_text = prev.text
        else:
            result.append(seg)

    return result
