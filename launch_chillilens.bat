@echo off
title ChilliLens AI - Sahabat Petani Cabai Indonesia (Streamlit)
cd /d "C:\Users\user\.gemini\antigravity\scratch\deteksi-daun-cabai"

netstat -ano | findstr ":8501" >nul 2>&1
if %errorlevel%==0 (
    echo ChilliLens Streamlit sudah berjalan. Membuka browser...
    start "" "http://localhost:8501"
    exit /b 0
)

echo Menyalakan ChilliLens AI (Streamlit)...
start "ChilliLens Streamlit Server" /min cmd /c "cd /d C:\Users\user\.gemini\antigravity\scratch\deteksi-daun-cabai && streamlit run streamlit_app.py --server.port 8501 --server.headless true"

for /L %%i in (1,1,25) do (
    timeout /t 1 /nobreak >nul
    netstat -ano | findstr ":8501" >nul 2>&1
    if not errorlevel 1 (
        start "" "http://localhost:8501"
        exit /b 0
    )
)

start "" "http://localhost:8501"
exit /b 0
