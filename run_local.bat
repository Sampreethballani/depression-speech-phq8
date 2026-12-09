@echo off
REM Starts the local Streamlit app on http://localhost:8501
REM
REM For the deployed build see render.yaml / DEPLOY_RENDER.md. This file is only
REM for the demo laptop and does not need the Windows scheduled task.
REM After the demo, remove the auto-start task with:
REM     schtasks /Delete /TN "DepressionSpeechLocal" /F
REM Uses pythonw.exe so there is NO console window that can be closed (which
REM previously sent CTRL_CLOSE_EVENT and made Streamlit print "Stopping...").
cd /d "%~dp0"
if not exist ".run" mkdir ".run"

if not exist ".venv\Scripts\pythonw.exe" (
  echo ERROR: .venv\Scripts\pythonw.exe not found. Run this from the project root.
  pause
  exit /b 1
)

".venv\Scripts\pythonw.exe" -m streamlit run app\streamlit_app.py ^
  --server.port 8501 ^
  --server.address 0.0.0.0 ^
  --server.headless true ^
  --browser.gatherUsageStats false >> ".run\streamlit.log" 2>&1
