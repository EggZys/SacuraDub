#!/bin/bash

echo "================================================"
echo "  🌸 Sakura Dub - Установка и запуск"
echo "================================================"
echo ""

# Проверка Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python не найден!"
    echo "Установите Python 3.10 или 3.11"
    exit 1
fi

echo "✓ Python найден"
echo ""

# Создание venv если не существует
if [ ! -d "venv" ]; then
    echo "📦 Создаю виртуальное окружение..."
    python3 -m venv venv
    echo "✓ venv создан"
    echo ""
fi

# Активация venv
echo "🔧 Активирую venv..."
source venv/bin/activate

# Проверка PyTorch
if ! python -c "import torch" &> /dev/null; then
    echo "📥 Устанавливаю PyTorch с CUDA..."
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
    echo "✓ PyTorch установлен"
    echo ""
fi

# Проверка зависимостей
if ! python -c "import flask" &> /dev/null; then
    echo "📥 Устанавливаю зависимости..."
    pip install -r requirements.txt
    echo "✓ Зависимости установлены"
    echo ""
fi

# Проверка ffmpeg
if ! command -v ffmpeg &> /dev/null; then
    echo "⚠️  ffmpeg не найден!"
    echo "Установите ffmpeg:"
    echo "  Ubuntu/Debian: sudo apt install ffmpeg"
    echo "  macOS: brew install ffmpeg"
    echo ""
fi

# Проверка Ollama
if ! curl -s http://localhost:11434/api/tags &> /dev/null; then
    echo "⚠️  Ollama не запущена!"
    echo ""
    echo "Откройте НОВЫЙ терминал и выполните:"
    echo "  ollama serve"
    echo ""
    echo "Затем в другом терминале:"
    echo "  ollama pull qwen2.5:14b"
    echo ""
    echo "После этого вернитесь сюда и нажмите Enter..."
    read
fi

echo "================================================"
echo "  🚀 Запускаю сервер..."
echo "================================================"
echo ""
echo "Откройте браузер: http://localhost:5000"
echo ""
echo "Для остановки нажмите Ctrl+C"
echo ""

python app.py
