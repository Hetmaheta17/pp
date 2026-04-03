# RehabFloor — Complete Setup Guide
## SSIP Gamified Rehabilitation System

---

## Quick Start (Laptop Demo — No Python Needed)

1. Open `frontend/index.html` in **Chrome** or **Edge**
2. Allow camera access when prompted
3. Add a patient → Select a game → Play
4. Session data saves automatically to browser storage

That's it. Works right now on your MacBook M2.

---

## Full Setup (With Python MediaPipe — High Accuracy)

### Step 1 — Install Python dependencies

```bash
# Make sure you have Python 3.9+ (check with python3 --version)
pip install fastapi uvicorn mediapipe opencv-python websockets aiofiles
```

### Step 2 — Run the server

```bash
cd rehabfloor/
python server.py
```

You should see:
```
✅ RehabFloor server started — http://localhost:8000
```

### Step 3 — Open the app

Open `frontend/index.html` in Chrome.

In the sidebar bottom, you'll see **"Python server online"** with a green dot.

### Step 4 — Switch to MediaPipe mode

Dashboard → Detection Mode → Click **"MediaPipe"**

Now the game uses full body pose detection — feet, ankles, knees tracked in real time.

---

## Project File Structure

```
rehabfloor/
├── server.py              ← Python FastAPI + MediaPipe backend
├── rehabfloor.db          ← SQLite database (auto-created)
├── frontend/
│   └── index.html         ← Complete frontend app
└── SETUP.md               ← This file
```

---

## API Endpoints (Python Server)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET    | /api/health | Check server status |
| POST   | /api/patients | Add new patient |
| GET    | /api/patients | List all patients |
| GET    | /api/patients/{id} | Get patient |
| DELETE | /api/patients/{id} | Delete patient |
| POST   | /api/sessions | Save session |
| GET    | /api/sessions/{patient_id} | Get patient sessions |
| GET    | /api/sessions/{patient_id}/summary | Get progress summary |
| WS     | /ws/pose | WebSocket pose detection |

---

## How MediaPipe Pose Detection Works

```
Webcam Frame
     ↓
Browser captures frame (320×240 JPEG)
     ↓
Sends via WebSocket to Python server
     ↓
MediaPipe detects 33 body landmarks
     ↓
Python calculates:
  - Cursor position (avg foot position)
  - Gait symmetry score (knee angle comparison)
  - Balance score (hip COM vs ankle base)
  - Step detection (ankle Y-axis delta)
  - Step count and average step length
     ↓
Returns JSON metrics to browser
     ↓
Game cursor moves, HUD updates
```

---

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| F | Toggle fullscreen (projector mode) |
| Esc | Exit current game |
| Mouse | Fallback cursor (always works) |

---

## Projector Setup (When You Get Hardware)

1. Connect projector to laptop (HDMI/USB-C)
2. Set projector to mirror or extend display
3. Point projector at floor (2m × 2m area)
4. Open game → Press **F** for fullscreen
5. Move fullscreen window to projector display
6. Mount depth camera (Intel RealSense) above floor area
7. In Python server: swap webcam index from 0 to camera device

---

## Upgrading Motion Detection Later

**Current (demo):** Webcam pixel optical flow
**Step 2:** Full body pose via MediaPipe (already built, run server.py)
**Step 3:** Intel RealSense depth camera → change `cv2.VideoCapture(0)` to RealSense SDK
**Step 4:** Pressure mat sensors → add serial port reader in server.py

---

## Data Storage

- **Without Python server:** All data saved in browser localStorage
- **With Python server:** Data saved in SQLite `rehabfloor.db`
- Session data syncs to both automatically
- Export patient data: `sqlite3 rehabfloor.db .dump > backup.sql`

---

## Troubleshooting

**Camera not working:**
→ Open Chrome settings → Privacy → Camera → Allow for this site

**Python server won't start:**
→ `pip install mediapipe` may need `pip3` on Mac
→ Try `pip3 install mediapipe opencv-python fastapi uvicorn`

**MediaPipe not detecting pose:**
→ Ensure full body is visible in camera frame
→ Improve room lighting
→ Move 2–3 metres from camera

**Game runs slow:**
→ Close other browser tabs
→ Lower webcam resolution in server.py (change 640→320)

---

## For SSIP Demo Presentation

1. Add 2-3 demo patients (e.g. "Demo Child", "Demo Elderly")
2. Play 3-4 sessions each to build session history
3. Show the progress charts in Patient Detail view
4. Demonstrate the improvement % badge
5. Show Python server terminal to prove ML backend
6. Press F for fullscreen to simulate projector floor

---

Built for SSIP 2024-25 | Sankalchand Patel University
Interactive Gamified Rehabilitation System
