@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

cd /d "%~dp0\.."
echo ==================================================
echo   Сборка ArchiveScanPro для Windows 10 / 11 (x64)
echo ==================================================

where python >nul 2>nul
if errorlevel 1 (
    echo [ОШИБКА] Python не найден в PATH. Установите Python 3.11 x64 с python.org.
    pause
    exit /b 1
)

if not exist ".venv_build" (
    echo [1/4] Создаём окружение сборки .venv_build...
    python -m venv .venv_build
    if errorlevel 1 exit /b 1
)

call ".venv_build\Scripts\activate.bat"

echo [2/4] Устанавливаем зависимости и PyInstaller...
python -m pip install --upgrade pip
pip install -r requirements.txt pyinstaller
if errorlevel 1 exit /b 1

echo [3/5] Проверяем/скачиваем локальную нейросеть DocAligner (FastViT-SA24)...
python tools\download_models.py
if errorlevel 1 exit /b 1

echo [4/5] Проверяем scantailor-cli.exe и библиотеки Qt4/libtiff...
python tools\extract_scantailor_dlls.py

echo [5/5] Собираем ArchiveScanPro.exe...
if exist "dist\ArchiveScanPro" rmdir /s /q "dist\ArchiveScanPro"
pyinstaller --noconfirm --clean build\ArchiveScanPro.spec
if errorlevel 1 (
    echo [ОШИБКА] Сборка PyInstaller завершилась с ошибкой.
    pause
    exit /b 1
)

echo Упаковываем переносимый архив dist\ArchiveScanPro-win64.zip...
powershell -NoProfile -Command "if (Test-Path 'dist\ArchiveScanPro-win64.zip') { Remove-Item 'dist\ArchiveScanPro-win64.zip' }; Compress-Archive -Path 'dist\ArchiveScanPro\*' -DestinationPath 'dist\ArchiveScanPro-win64.zip'"

echo.
echo [ГОТОВО]
echo   Папка программы : dist\ArchiveScanPro\ArchiveScanPro.exe
echo   Архив для раздачи: dist\ArchiveScanPro-win64.zip
echo.
pause
