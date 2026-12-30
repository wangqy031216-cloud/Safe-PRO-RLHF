@echo off
REM One-click reproduction & verification script for Windows (Group 20 Safe-RLHF PRO)
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo === [Group 20 Safe-RLHF PRO] One-Click Reproduction (Windows) ===
python --version || (echo Python 3 is required. & exit /b 1)

if "%1"=="--install" (
    echo [0/4] Installing CPU dependencies...
    python -m pip install -r requirements.txt || exit /b 1
)

echo [1/4] Checking Python dependencies...
python -c "import numpy, matplotlib, PIL; print('Dependencies OK')" || exit /b 1

echo [2/4] Exporting traceable CSV tables from raw logs...
python main.py export-csv || exit /b 1

echo [3/4] Reproducing all 6 publication-grade figures...
python main.py reproduce-figures || exit /b 1

echo [4/4] Running automated integrity unit tests...
python main.py verify || exit /b 1
python main.py show-summary || exit /b 1

echo === ALL CHECKS, CSV EXPORTS, AND 6 FIGURES PASSED ===
endlocal
