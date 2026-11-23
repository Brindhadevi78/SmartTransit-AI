@echo off
echo ========================================================
echo Starting SmartTransit AI Web Dashboard...
echo ========================================================
cd /d "%~dp0\smartbus_ai"
streamlit run app.py
pause
