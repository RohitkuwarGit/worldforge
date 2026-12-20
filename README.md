# WorldForge – Member 3: Streaming & UI

This is a runnable starter project for the Streaming & UI role.

## Included
- React + Vite dashboard
- W/A/S/D and on-screen controls
- WebRTC video stream with Python aiortc
- WebRTC DataChannel for actions
- Demo simulator (works before Member 2's AI model is ready)
- Browser FPS and action acknowledgement latency
- Model integration placeholder

The demo simulator is NOT the trained WorldForge AI model.

## Requirements
Python 3.10+, Node.js 18+ (20 LTS recommended), VS Code.

## Run backend (PowerShell)
```powershell
cd backend
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
If activation is blocked:
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Health check: http://localhost:8000/health

## Run frontend (new terminal)
```powershell
cd frontend
npm install
npm run dev
```
Open http://localhost:5173.

Click Connect, then use W/A/S/D or the on-screen buttons.
