@echo off
REM Launch the Product Intelligence web app (Windows).
cd /d "%~dp0"
python -m streamlit run app\Home.py %*
