<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=20,12,6&height=180&section=header&text=🌸%20Sakura%20Dub&fontSize=60&fontColor=fff&fontAlignY=55&desc=Anime+auto-dubbing+pipeline+%7C+RU+voice+cloning&descSize=16&descAlignY=75&animation=twinkling" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logoColor=white)

<br/>

> **Веб-интерфейс для автоматической озвучки аниме на русском языке.**
> Транскрипция → перевод → диаризация → синтез голоса — всё в одном пайплайне.

</div>

---

## 🔧 Как это работает

```
┌─────────────┐    ┌──────────────┐    ┌─────────────────┐    ┌──────────────┐
│  Видео/аудио│ →  │  Whisper ASR │ →  │  Ollama / API   │ →  │  TTS / RVC   │
│   (.mp4)    │    │ транскрипция │    │    перевод RU   │    │  озвучивание │
└─────────────┘    └──────────────┘    └─────────────────┘    └──────────────┘
                                              ↑
                                    ┌─────────────────┐
                                    │    pyannote     │
                                    │  диаризация     │
                                    │ (кто говорит?)  │
                                    └─────────────────┘
```

---

## ⚡ Установка

### 1. PyTorch с CUDA — **первым делом**

```bash
pip install torch==2.3.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121
```

### 2. Зависимости

```bash
pip install -r requirements.txt
```

### 3. Ollama (для локального перевода)

```bash
# В отдельном терминале
ollama serve

# Выбери модель
ollama pull qwen2.5:14b   # рекомендуется
ollama pull llama3.1:8b   # если мало VRAM
```

> Или используй внешний API для перевода — настраивается в интерфейсе.

---

## 🚀 Запуск

```bash
# Windows
start.bat

# Linux / macOS
bash start.sh

# Вручную
python app.py
```

Открой в браузере: **http://localhost:5000**

---

## 🧠 Модели для перевода

| Модель | VRAM | Качество |
|--------|------|----------|
| `qwen2.5:14b` | ~9 GB | ★★★★★ лучший |
| `llama3.1:8b` | ~5 GB | ★★★★☆ хороший |
| `mistral:7b`  | ~4 GB | ★★★☆☆ базовый |

---

## 🔬 Что под капотом

<details>
<summary><b>Транскрипция (faster-whisper)</b></summary>
<br/>

- `beam_size=10` — больше гипотез, выше точность
- `best_of=5` — несколько попыток с temperature sampling
- `patience=2.0` — beam search не торопится
- Температурный fallback `[0.0 → 1.0]` — если уверенность низкая
- `word_timestamps=True` — точные границы по словам, не обрезает фразы
- `speech_pad_ms=400` — 400 мс отступ вокруг речи
- `hallucination_silence_threshold=2.0` — убирает галлюцинации в тишине
- Фильтрация типичных артефактов Whisper (субтитры, логотипы)
- Мёрдж коротких сегментов < 0.5s

</details>

<details>
<summary><b>Перевод (Ollama / API)</b></summary>
<br/>

- Батчинг по 8 реплик с контекстом предыдущих переводов
- Системный промпт с примерами разговорного стиля
- Retry-логика — 3 попытки при сбое
- Постобработка: убирает артефакты модели
- Нумерованный формат батча для надёжного парсинга

</details>

<details>
<summary><b>Диаризация (pyannote)</b></summary>
<br/>

Определяет, кто говорит в каждый момент — разные персонажи получают разные голоса.

**Требует HuggingFace токен:**

1. Прими условия: [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
2. Прими условия: [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
3. Создай токен: [hf.co/settings/tokens](https://hf.co/settings/tokens) → New Token (Read)
4. Вставь в поле **"HuggingFace токен"** в интерфейсе

> Без токена — все персонажи говорят одним голосом.

</details>

---

## 📋 Требования

- Python **3.10 / 3.11**
- NVIDIA GPU с CUDA 12.1+
- 8+ GB VRAM (рекомендуется 12+)
- Ollama (для локального перевода) или внешний API

---

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=20,12,6&height=100&section=footer" width="100%"/>

<div align="center">
<sub>Made with 🌸 by <a href="https://github.com/EggZys">EggZys</a></sub>
</div>
