"""
translator.py — перевод через Ollama с современным разговорным русским.

Ключевые улучшения:
- Расширенный системный промпт с примерами стиля
- Батчинг по 5-10 реплик (контекст + скорость)
- Retry логика
- Постобработка: убирает артефакты, исправляет пунктуацию
"""

import requests
import json
import re
import time
from typing import List, Optional
from .transcriber import Segment


SYSTEM_PROMPT = """Ты профессиональный переводчик аниме. Переводишь с японского или английского на современный русский язык.

СТИЛЬ ПЕРЕВОДА:
- Живой разговорный русский, как говорят сейчас — не как в учебнике
- Чуть современный: "да ладно", "серьёзно?", "ну и что", "слушай", "короче", "вот это да"
- Минимум слэнга — только там, где это естественно для персонажа
- Эмоции передавай через интонацию и слова, не через восклицательные знаки
- НЕ переводи имена людей и названия (Naruto, Sasuke, Konoha — остаются как есть)
- Сохраняй характер персонажа: грубый — грубоват, нежный — мягко говорит, детский — проще слова

ПРИМЕРЫ:
❌ "Я не желаю более терпеть подобное обращение!" 
✓  "Хватит так со мной обращаться!"

❌ "Полагаю, данная ситуация весьма затруднительна."
✓  "Ну и ситуация, ничего не скажешь."

❌ "Эй! Что ты творишь, чёрт возьми?!"
✓  "Эй, ты что вообще делаешь?"

❌ "Я тебя люблю, Сакура-чан."
✓  "Я люблю тебя, Sakura."

ПРАВИЛА:
- Отвечай ТОЛЬКО переводом, без пояснений и кавычек
- Один оригинал = одна строка перевода
- Не добавляй слова которых нет в оригинале
- Длина перевода должна быть близка к оригиналу
"""

BATCH_PROMPT_TEMPLATE = """Переведи каждую строку отдельно. Одна строка оригинала = одна строка перевода. Сохрани нумерацию.

{lines}

Ответ — только пронумерованные переводы, без пояснений:"""


class Translator:
    def __init__(
        self,
        model: str = "llama3.1:8b",
        host: str = "http://localhost:11434",
        batch_size: int = 8,
        max_retries: int = 3,
    ):
        self.model = model
        self.host = host
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._check_connection()

    def _check_connection(self):
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            models = [m["name"] for m in r.json().get("models", [])]
            available = [m for m in models if self.model.split(":")[0] in m]
            if available:
                print(f"[Translator] Ollama: {self.model} ✓")
            else:
                print(f"[Translator] ⚠ Модель '{self.model}' не найдена. Доступные: {models}")
                print(f"[Translator]   Запусти: ollama pull {self.model}")
        except requests.ConnectionError:
            print("[Translator] ⚠ Ollama не запущена! Запусти: ollama serve")

    def _call_ollama(self, prompt: str, context_segments: List[str] = None) -> str:
        """Один вызов Ollama с retry логикой."""
        ctx = ""
        if context_segments:
            ctx = "\n\nКонтекст (предыдущие переведённые реплики):\n"
            ctx += "\n".join(f"  {s}" for s in context_segments[-4:])

        full_prompt = ctx + "\n\n" + prompt if ctx else prompt

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": full_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0.25,
                "top_p": 0.9,
                "repeat_penalty": 1.1,
                "num_predict": 512,
            },
        }

        for attempt in range(self.max_retries):
            try:
                resp = requests.post(
                    f"{self.host}/api/chat",
                    json=payload,
                    timeout=120,
                )
                resp.raise_for_status()
                return resp.json()["message"]["content"].strip()
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(1.5 * (attempt + 1))

        return ""

    def _translate_batch(self, texts: List[str], context: List[str]) -> List[str]:
        """Переводит батч строк, возвращает список переводов той же длины."""
        if not texts:
            return []

        # Нумерованный список для надёжного парсинга
        numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))
        prompt = BATCH_PROMPT_TEMPLATE.format(lines=numbered)

        try:
            raw = self._call_ollama(prompt, context)
            results = _parse_numbered_response(raw, len(texts))

            # fallback: если парсинг не сработал — переводим по одному
            if len(results) != len(texts):
                results = []
                for t in texts:
                    try:
                        r = self._call_ollama(f"Переведи на русский:\n{t}", context)
                        results.append(_postprocess(r))
                    except Exception:
                        results.append(t)  # оригинал как fallback
            else:
                results = [_postprocess(r) for r in results]

            return results

        except Exception as e:
            print(f"[Translator] Ошибка батча: {e}")
            return texts  # возвращаем оригиналы при ошибке

    def translate_segments(
        self,
        segments: List[Segment],
        progress_cb=None,
    ) -> List[Segment]:
        total = len(segments)
        print(f"[Translator] Перевод {total} реплик батчами по {self.batch_size}...")

        recent_translations = []

        for batch_start in range(0, total, self.batch_size):
            batch = segments[batch_start: batch_start + self.batch_size]
            texts = [seg.text for seg in batch]

            translations = self._translate_batch(texts, recent_translations)

            for seg, trans in zip(batch, translations):
                seg.translated_text = trans
                recent_translations.append(trans)

            done = min(batch_start + self.batch_size, total)
            print(f"[Translator] {done}/{total}")
            if progress_cb:
                progress_cb(done, total, "translate")

        print("[Translator] Перевод завершён.")
        return segments


def _parse_numbered_response(raw: str, expected: int) -> List[str]:
    """Парсит нумерованный список из ответа модели."""
    lines = raw.strip().split("\n")
    results = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
        # убираем нумерацию: "1. ", "1) ", "1- "
        m = re.match(r"^\d+[\.\)\-]\s*(.+)$", line)
        if m:
            results.append(m.group(1).strip())

    return results if len(results) == expected else []


def _postprocess(text: str) -> str:
    """Убирает артефакты из перевода."""
    # убираем кавычки вокруг всего текста
    text = re.sub(r'^["""\']+|["""\']+$', "", text.strip())

    # убираем типичные артефакты Ollama
    for prefix in ["Перевод:", "Translation:", "RU:", "Русский:"]:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()

    # убираем двойные пробелы
    text = re.sub(r" {2,}", " ", text)

    return text.strip()
