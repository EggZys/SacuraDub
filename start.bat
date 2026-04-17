@echo off
chcp 65001 >nul
echo ================================================
echo   🌸 Sakura Dub - Установка и запуск
echo ================================================
echo.

REM Проверка Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python не найден!
    echo Установите Python 3.10 или 3.11 с https://www.python.org/downloads/
    pause
    exit /b 1
)

echo ✓ Python найден
echo.

REM Создание venv если не существует
if not exist "venv" (
    echo 📦 Создаю виртуальное окружение...
    python -m venv venv
    echo ✓ venv создан
    echo.
)

REM Активация venv
echo 🔧 Активирую venv...
call venv\Scripts\activate.bat

REM Проверка PyTorch
python -c "import torch" >nul 2>&1
if errorlevel 1 (
    echo 📥 Устанавливаю PyTorch с CUDA...
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
    echo ✓ PyTorch установлен
    echo.
)

REM Проверка зависимостей
python -c "import flask" >nul 2>&1
if errorlevel 1 (
    echo 📥 Устанавливаю зависимости...
    pip install -r requirements.txt
    echo ✓ Зависимости установлены
    echo.
)

REM Проверка ffmpeg
ffmpeg -version >nul 2>&1
if errorlevel 1 (
    echo ⚠️  ffmpeg не найден в PATH!
    echo Установите ffmpeg и добавьте в PATH
    echo Скачать: https://github.com/BtbN/FFmpeg-Builds/releases
    echo.
)

REM Проверка Ollama
curl -s http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 (
    echo ⚠️  Ollama не запущена!
    echo.
    echo Откройте НОВЫЙ терминал и выполните:
    echo   ollama serve
    echo.
    echo Затем в другом терминале:
    echo   ollama pull qwen2.5:14b
    echo.
    echo После этого вернитесь сюда и нажмите любую клавишу...
    pause >nul
)

echo ================================================
echo   🚀 Запускаю сервер...
echo ================================================
echo.
echo Откройте браузер: http://localhost:5000
echo.
echo Для остановки нажмите Ctrl+C
echo.

python app.py
