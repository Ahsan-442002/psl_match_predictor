@echo off
REM Starts the PSL Matchup Predictor in your browser (uses the python_ml conda environment).
cd /d "%~dp0.."
"%USERPROFILE%\miniconda3\envs\python_ml\python.exe" -m streamlit run psl_app\app.py --server.headless false
pause
