@echo off
title ChilliLens - Sahabat Petani Cabai Indonesia
cd /d "C:\Users\user\.gemini\antigravity\scratch\deteksi-daun-cabai"

netstat -ano | findstr "127.0.0.1:5000" >nul 2>&1
if %errorlevel%==0 (
    echo ChilliLens sudah berjalan. Membuka browser...
    start "" "http://127.0.0.1:5000"
    exit /b 0
)

echo Menyalakan ChilliLens AI (memuat model daun cabai)...
start "ChilliLens AI Server" /min cmd /c "cd /d C:\Users\user\.gemini\antigravity\scratch\deteksi-daun-cabai && python app.py"

:: Tunggu server siap (maksimal 25 detik)
for /L %%i in (1,1,25) do (
    timeout /t 1 /nobreak >nul
    netstat -ano | findstr "127.0.0.1:5000" >nul 2>&1
    if not errorlevel 1 (
        start "" "http://127.0.0.1:5000"
        exit /b 0
    )
)

start "" "http://127.0.0.1:5000"
exit /b 0
