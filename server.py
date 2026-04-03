"""
RehabFloor — Python MediaPipe Backend
=====================================
Provides real-time foot/pose detection via WebSocket.
Stores patient data in SQLite.

Install:
    pip install fastapi uvicorn mediapipe opencv-python websockets aiofiles

Run:
    python server.py
"""

import asyncio
import base64
import json
import math
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from contextlib import asynccontextmanager

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List

# Suppress MediaPipe warnings
import os
os.environ['GLOG_minloglevel'] = '3'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Context manager to suppress C++ level warnings from MediaPipe (NORM_RECT)
from contextlib import contextmanager

@contextmanager
def suppress_mediapipe_warnings():
    """Suppress stderr to hide C++ level MediaPipe warnings (landmark_projection_calculator.cc)"""
    stderr_fd = sys.stderr.fileno()
    saved_stderr = os.dup(stderr_fd)
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, stderr_fd)
        os.close(devnull)
        yield
    finally:
        os.dup2(saved_stderr, stderr_fd)
        os.close(saved_stderr)

# ─────────────────────────────────────────
# MEDIAPIPE SETUP
# ─────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers import rect as rect_module

# Create pose landmarker
base_options = python.BaseOptions(model_asset_path="pose_landmarker.task")
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    min_pose_detection_confidence=0.6,
    min_pose_presence_confidence=0.6,
    min_tracking_confidence=0.5,
    output_segmentation_masks=False
)

pose = vision.PoseLandmarker.create_from_options(options)

# Landmark indices we care about for rehab
LANDMARKS = {
    "left_shoulder":  11,
    "right_shoulder": 12,
    "left_hip":       23,
    "right_hip":      24,
    "left_knee":      25,
    "right_knee":     26,
    "left_ankle":     27,
    "right_ankle":    28,
    "left_foot":      31,
    "right_foot":     32,
}

# ─────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────
DB_PATH = Path("rehabfloor.db")

def init_db():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS patients (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL,
            age         INTEGER,
            gender      TEXT,
            condition   TEXT,
            therapist   TEXT,
            created_at  TEXT DEFAULT (datetime('now')),
            notes       TEXT
        );

        CREATE TABLE IF NOT EXISTS sessions (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id    INTEGER REFERENCES patients(id),
            game          TEXT,
            score         INTEGER DEFAULT 0,
            hits          INTEGER DEFAULT 0,
            misses        INTEGER DEFAULT 0,
            accuracy      REAL DEFAULT 0,
            duration      INTEGER DEFAULT 0,
            difficulty    INTEGER DEFAULT 1,
            gait_score    REAL DEFAULT 0,
            balance_score REAL DEFAULT 0,
            step_count    INTEGER DEFAULT 0,
            avg_step_len  REAL DEFAULT 0,
            started_at    TEXT DEFAULT (datetime('now')),
            notes         TEXT
        );

        CREATE TABLE IF NOT EXISTS movement_events (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id   INTEGER REFERENCES sessions(id),
            timestamp    REAL,
            event_type   TEXT,
            left_foot_x  REAL, left_foot_y  REAL,
            right_foot_x REAL, right_foot_y REAL,
            balance_x    REAL, balance_y    REAL,
            step_length  REAL,
            gait_quality REAL
        );
    """)
    con.commit()
    con.close()

def get_db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

# ─────────────────────────────────────────
# POSE ANALYSIS HELPERS
# ─────────────────────────────────────────
class PoseAnalyzer:
    def __init__(self):
        self.prev_left  = None
        self.prev_right = None
        self.steps = []
        self.balance_history = []

    def analyze(self, landmarks, frame_w, frame_h):
        """
        Extract rehab-relevant metrics from MediaPipe landmarks.
        Returns dict with foot positions, gait score, balance score.
        """
        if not landmarks:
            return None

        # Support both MediaPipe Task v0-style: landmarks is container with .landmark,
        # and the fallback on some versions (or different result object) where pose_landmarks[0] yields a list.
        if hasattr(landmarks, "landmark"):
            lm = landmarks.landmark
        elif hasattr(landmarks, "landmarks"):
            lm = landmarks.landmarks
        elif isinstance(landmarks, list):
            lm = landmarks
        else:
            raise TypeError(f"Unexpected landmark payload type {type(landmarks)}")

        def get(idx):
            l = lm[idx]
            return {
                "x": l.x * frame_w,
                "y": l.y * frame_h,
                "z": l.z,
                "vis": l.visibility
            }

        left_ankle  = get(LANDMARKS["left_ankle"])
        right_ankle = get(LANDMARKS["right_ankle"])
        left_foot   = get(LANDMARKS["left_foot"])
        right_foot  = get(LANDMARKS["right_foot"])
        left_hip    = get(LANDMARKS["left_hip"])
        right_hip   = get(LANDMARKS["right_hip"])
        left_knee   = get(LANDMARKS["left_knee"])
        right_knee  = get(LANDMARKS["right_knee"])

        # ── Balance score ──
        # Center of mass ≈ midpoint of hips
        com_x = (left_hip["x"] + right_hip["x"]) / 2
        com_y = (left_hip["y"] + right_hip["y"]) / 2
        # Support base = midpoint of ankles
        base_x = (left_ankle["x"] + right_ankle["x"]) / 2
        lateral_offset = abs(com_x - base_x) / frame_w
        balance_score = max(0, 100 - lateral_offset * 400)
        self.balance_history.append(balance_score)
        if len(self.balance_history) > 30:
            self.balance_history.pop(0)
        avg_balance = sum(self.balance_history) / len(self.balance_history)

        # ── Step detection ──
        step_length = 0.0
        step_detected = False
        if self.prev_left and self.prev_right:
            dl = abs(left_ankle["y"] - self.prev_left["y"])
            dr = abs(right_ankle["y"] - self.prev_right["y"])
            step_length = abs(left_ankle["x"] - right_ankle["x"]) / frame_w
            if dl > 15 or dr > 15:
                step_detected = True
                self.steps.append(step_length)

        self.prev_left  = left_ankle
        self.prev_right = right_ankle

        # ── Gait symmetry ──
        left_knee_angle  = self._angle(left_hip,  left_knee,  left_ankle)
        right_knee_angle = self._angle(right_hip, right_knee, right_ankle)
        symmetry = 100 - min(100, abs(left_knee_angle - right_knee_angle) * 2)

        # ── Cursor position for game (more stable body center) ──
        # Use foot + hip average to reduce jitter and better represent whole-body movement.
        cursor_x = (left_foot["x"] + right_foot["x"] + left_hip["x"] + right_hip["x"]) / 4
        cursor_y = (left_foot["y"] + right_foot["y"] + left_hip["y"] + right_hip["y"]) / 4

        # apply simple smoothing across frames in server as well
        if hasattr(self, 'prev_cursor') and self.prev_cursor is not None:
            cursor_x = self.prev_cursor[0] * 0.6 + cursor_x * 0.4
            cursor_y = self.prev_cursor[1] * 0.6 + cursor_y * 0.4
        self.prev_cursor = (cursor_x, cursor_y)

        return {
            "cursor_x":      cursor_x / frame_w,   # normalized 0–1
            "cursor_y":      cursor_y / frame_h,
            "left_foot":     {"x": left_foot["x"] / frame_w, "y": left_foot["y"] / frame_h},
            "right_foot":    {"x": right_foot["x"] / frame_w, "y": right_foot["y"] / frame_h},
            "balance_score": round(avg_balance, 1),
            "gait_score":    round(symmetry, 1),
            "step_detected": step_detected,
            "step_length":   round(step_length, 3),
            "step_count":    len(self.steps),
            "avg_step_len":  round(sum(self.steps)/len(self.steps), 3) if self.steps else 0,
            "visibility":    round((left_ankle["vis"] + right_ankle["vis"]) / 2, 2),
        }

    def _angle(self, a, b, c):
        """Angle at point b in degrees."""
        ba = (a["x"]-b["x"], a["y"]-b["y"])
        bc = (c["x"]-b["x"], c["y"]-b["y"])
        dot = ba[0]*bc[0] + ba[1]*bc[1]
        mag = (math.hypot(*ba) * math.hypot(*bc)) + 1e-6
        return math.degrees(math.acos(max(-1, min(1, dot/mag))))

    def reset(self):
        self.prev_left = self.prev_right = None
        self.steps = []
        self.balance_history = []

# ─────────────────────────────────────────
# PYDANTIC MODELS
# ─────────────────────────────────────────
class PatientCreate(BaseModel):
    name: str
    age: int
    gender: str
    condition: str
    therapist: str
    notes: Optional[str] = ""

class SessionCreate(BaseModel):
    patient_id: int
    game: str
    score: int
    hits: int
    misses: int
    accuracy: float
    duration: int
    difficulty: int
    gait_score: float
    balance_score: float
    step_count: int
    avg_step_len: float
    notes: Optional[str] = ""

# ─────────────────────────────────────────
# APP
# ─────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    print("✅ RehabFloor server started — http://localhost:8002")
    yield
    pose.close()

app = FastAPI(title="RehabFloor API", lifespan=lifespan)

app.add_middleware(CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Serve frontend
@app.get("/")
def root(): return FileResponse("index.html")

# ─────────────────────────────────────────
# PATIENT ROUTES
# ─────────────────────────────────────────
@app.post("/api/patients")
def create_patient(p: PatientCreate):
    db = get_db()
    cur = db.execute(
        "INSERT INTO patients (name,age,gender,condition,therapist,notes) VALUES (?,?,?,?,?,?)",
        (p.name, p.age, p.gender, p.condition, p.therapist, p.notes)
    )
    db.commit()
    pid = cur.lastrowid
    db.close()
    return {"id": pid, "message": "Patient created"}

@app.get("/api/patients")
def list_patients():
    db = get_db()
    rows = db.execute(
        "SELECT p.*, COUNT(s.id) as session_count FROM patients p "
        "LEFT JOIN sessions s ON s.patient_id=p.id GROUP BY p.id ORDER BY p.name"
    ).fetchall()
    db.close()
    return [dict(r) for r in rows]

@app.get("/api/patients/{pid}")
def get_patient(pid: int):
    db = get_db()
    row = db.execute("SELECT * FROM patients WHERE id=?", (pid,)).fetchone()
    db.close()
    if not row: raise HTTPException(404, "Patient not found")
    return dict(row)

@app.delete("/api/patients/{pid}")
def delete_patient(pid: int):
    db = get_db()
    db.execute("DELETE FROM sessions WHERE patient_id=?", (pid,))
    db.execute("DELETE FROM patients WHERE id=?", (pid,))
    db.commit()
    db.close()
    return {"message": "Deleted"}

# ─────────────────────────────────────────
# SESSION ROUTES
# ─────────────────────────────────────────
@app.post("/api/sessions")
def save_session(s: SessionCreate):
    db = get_db()
    cur = db.execute("""
        INSERT INTO sessions
        (patient_id,game,score,hits,misses,accuracy,duration,difficulty,
         gait_score,balance_score,step_count,avg_step_len,notes)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (s.patient_id, s.game, s.score, s.hits, s.misses, s.accuracy,
          s.duration, s.difficulty, s.gait_score, s.balance_score,
          s.step_count, s.avg_step_len, s.notes))
    db.commit()
    sid = cur.lastrowid
    db.close()
    return {"id": sid, "message": "Session saved"}

@app.get("/api/sessions/{patient_id}")
def get_sessions(patient_id: int):
    db = get_db()
    rows = db.execute(
        "SELECT * FROM sessions WHERE patient_id=? ORDER BY started_at DESC",
        (patient_id,)
    ).fetchall()
    db.close()
    return [dict(r) for r in rows]

@app.get("/api/sessions/{patient_id}/summary")
def session_summary(patient_id: int):
    db = get_db()
    rows = db.execute(
        "SELECT * FROM sessions WHERE patient_id=? ORDER BY started_at ASC",
        (patient_id,)
    ).fetchall()
    db.close()
    sessions = [dict(r) for r in rows]
    if not sessions:
        return {"sessions": [], "improvement": 0}

    # Calculate improvement trend
    if len(sessions) >= 2:
        first_acc = sessions[0]["accuracy"]
        last_acc  = sessions[-1]["accuracy"]
        improvement = round(last_acc - first_acc, 1)
    else:
        improvement = 0

    return {
        "sessions": sessions,
        "total_sessions": len(sessions),
        "avg_accuracy":   round(sum(s["accuracy"] for s in sessions)/len(sessions), 1),
        "avg_gait":       round(sum(s["gait_score"] for s in sessions)/len(sessions), 1),
        "avg_balance":    round(sum(s["balance_score"] for s in sessions)/len(sessions), 1),
        "total_steps":    sum(s["step_count"] for s in sessions),
        "improvement":    improvement,
    }

# ─────────────────────────────────────────
# WEBSOCKET — POSE DETECTION
# ─────────────────────────────────────────
@app.websocket("/ws/pose")
async def pose_websocket(ws: WebSocket):
    await ws.accept()
    analyzer = PoseAnalyzer()
    print("📡 Pose WebSocket connected")

    try:
        while True:
            data = await ws.receive_text()
            msg  = json.loads(data)

            if msg.get("type") == "reset":
                analyzer.reset()
                await ws.send_text(json.dumps({"type": "reset_ok"}))
                continue

            if msg.get("type") == "frame":
                # Decode base64 frame from browser
                img_b64 = msg["frame"].split(",")[-1]
                img_bytes = base64.b64decode(img_b64)
                np_arr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if frame is None:
                    continue

                h, w = frame.shape[:2]

                # Crop to square to avoid distortion and NORM_RECT warning
                side = min(w, h)
                if w > h:
                    x0 = (w - side) // 2
                    y0 = 0
                else:
                    x0 = 0
                    y0 = (h - side) // 2

                cropped = frame[y0:y0 + side, x0:x0 + side]
                rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # Suppress C++ level NORM_RECT warning from MediaPipe
                with suppress_mediapipe_warnings():
                    results = pose.detect(mp_image)

                # Extract landmarks from results
                landmarks = results.pose_landmarks[0] if results and results.pose_landmarks else None

                metrics = analyzer.analyze(landmarks, side, side)
                if metrics:
                    # convert normalized coordinate back to original frame dimensions
                    metrics['cursor_x'] = (metrics['cursor_x'] + x0) / w
                    metrics['cursor_y'] = (metrics['cursor_y'] + y0) / h
                    metrics['left_foot']['x'] = (metrics['left_foot']['x'] + x0) / w
                    metrics['left_foot']['y'] = (metrics['left_foot']['y'] + y0) / h
                    metrics['right_foot']['x'] = (metrics['right_foot']['x'] + x0) / w
                    metrics['right_foot']['y'] = (metrics['right_foot']['y'] + y0) / h

                    # add landmark tracker points
                    if landmarks:
                        lm = landmarks.landmark if hasattr(landmarks, "landmark") else (landmarks.landmarks if hasattr(landmarks, "landmarks") else landmarks)
                        metrics['landmarks'] = [{'x': (lm[i].x * side + x0) / w, 'y': (lm[i].y * side + y0) / h, 'z': lm[i].z, 'vis': lm[i].visibility} for i in range(len(lm))]
                
                if metrics:
                    await ws.send_text(json.dumps({
                        "type": "pose",
                        **metrics
                    }))
                else:
                    await ws.send_text(json.dumps({
                        "type": "no_pose",
                        "message": "No body detected — ensure full body is visible"
                    }))
                continue

    except WebSocketDisconnect:
        print("📡 Pose WebSocket disconnected")
    except Exception as e:
        print(f"⚠ WebSocket error: {e}")

# ─────────────────────────────────────────
# HEALTH CHECK
# ─────────────────────────────────────────
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "mediapipe": True,
        "time": datetime.now().isoformat()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002, reload=False)
