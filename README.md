# RehabFloor — Production v1.0
Interactive Gamified Physiotherapy System
Sankalchand Patel University · SSIP 2024-25

## Quick Start

### 1. Install Python dependencies
pip install -r requirements.txt

### 2. Start the server
python server.py

You should see:
  ✅ RehabFloor Production Server  http://localhost:8002

### 3. Open the app
Open index.html in Chrome (same folder as server.py)

## Files
- index.html            Frontend application
- server.py             Python FastAPI + MediaPipe backend
- pose_landmarker.task  BlazePose Heavy model (5.6 MB, highest accuracy)
- rehabfloor.db         SQLite database (auto-created on first run)
- requirements.txt      Python dependencies

## Features
- Patient registration with full clinical profile
- 6 physiotherapy exercises with body-part filtering
- Footprint Path game: blue circles = +points, red circles = avoid
- Real-time joint angle display (knee, hip, trunk)
- Per-session ROM (Range of Motion) tracking
- Improvement tracking vs previous session
- Clinical reports per patient
- Projector-ready fullscreen mode (press F)
- Dual storage: browser localStorage + SQLite

## Body-Part Modes
- LEG mode:  Only hip/knee/ankle/foot landmarks tracked (exercises 1-4)
- ARM mode:  Only shoulder/elbow/wrist landmarks tracked (exercise 5)
- FULL BODY: All landmarks tracked (exercise 6)

## Tracking
- Model: pose_landmarker_heavy (BlazePose GHUM, 33 landmarks)
- Pre-processing: CLAHE contrast + Gaussian denoise (MacBook M2 optimised)
- Smoothing: Visibility-weighted EMA per landmark
- Step detection: Y-delta + Z-depth (ankle depth) fusion

## API Endpoints
GET  /api/health
GET  /api/patients
POST /api/patients
GET  /api/patients/{id}
PUT  /api/patients/{id}
DELETE /api/patients/{id}
GET  /api/exercises
POST /api/sessions
GET  /api/sessions/patient/{id}
GET  /api/sessions/patient/{id}/summary
GET  /api/report/patient/{id}
WS   /ws/pose
