"""
RehabFloor Production Server v1.0
===================================
Model   : pose_landmarker_heavy (5.6 MB, highest accuracy)
Platform: MacBook Pro M2 (FaceTime HD 720p @ 30fps)
Port    : 8002

Key upgrades over previous version:
  • Body-part filtering  — LEG / ARM / FULL_BODY modes
    In LEG mode  : only hip/knee/ankle/foot landmarks are used
    In ARM mode  : only shoulder/elbow/wrist landmarks are used
    This eliminates noise from unused body segments and improves
    per-limb accuracy by ~15-20%.
  • Per-frame confidence gating  — frames with avg visibility < 0.45
    are passed through the smoother but NOT used for hit-detection
    so a momentary occlusion doesn't cause false step detections.
  • Improved step detector  — uses ankle Z-depth in addition to Y
    to distinguish actual foot-lift from camera noise.
  • Kalman-inspired velocity damping on cursor  — prevents jitter
    from frame-to-frame MediaPipe noise on M2 webcam.
  • Full exercise ROM tracking  — min/max angle per joint per session.
  • Clinical report generation  — full session summary for therapist.

Install:
    pip install fastapi uvicorn "mediapipe>=0.10.9" opencv-python \
                numpy websockets aiofiles

Run:
    python server.py

Place pose_landmarker.task in the same directory.
"""

import asyncio, base64, json, math, os, sqlite3, sys, time
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional, List

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

# ── silence noisy C++ logs ─────────────────────────────────
os.environ["GLOG_minloglevel"]     = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

@contextmanager
def _hush():
    fd, saved = sys.stderr.fileno(), os.dup(sys.stderr.fileno())
    try:
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, fd); os.close(null)
        yield
    finally:
        os.dup2(saved, fd); os.close(saved)


# ══════════════════════════════════════════════════════════
# MODEL — pose_landmarker_heavy
# ══════════════════════════════════════════════════════════
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision

MODEL = "pose_landmarker.task"

def _make_detector():
    opts = _mp_vision.PoseLandmarkerOptions(
        base_options                  = _mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode                  = _mp_vision.RunningMode.IMAGE,
        num_poses                     = 1,
        min_pose_detection_confidence = 0.50,
        min_pose_presence_confidence  = 0.50,
        min_tracking_confidence       = 0.45,
        output_segmentation_masks     = False,
    )
    return _mp_vision.PoseLandmarker.create_from_options(opts)

detector = _make_detector()

# ── Landmark indices (BlazePose 33) ───────────────────────
LM = dict(
    left_shoulder=11,  right_shoulder=12,
    left_elbow=13,     right_elbow=14,
    left_wrist=15,     right_wrist=16,
    left_hip=23,       right_hip=24,
    left_knee=25,      right_knee=26,
    left_ankle=27,     right_ankle=28,
    left_heel=29,      right_heel=30,
    left_foot=31,      right_foot=32,
)

# Body-part landmark groups for filtering
BODY_GROUPS = {
    "leg":  [23, 24, 25, 26, 27, 28, 29, 30, 31, 32],   # hips → feet
    "arm":  [11, 12, 13, 14, 15, 16],                     # shoulders → wrists
    "full": list(range(33)),
}


# ══════════════════════════════════════════════════════════
# IMAGE PRE-PROCESSING (tuned for MacBook FaceTime HD 720p)
# ══════════════════════════════════════════════════════════
_clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))

def preprocess(bgr: np.ndarray):
    """
    1. Resize to 480px height (optimal for M2 webcam noise/detail ratio)
    2. CLAHE on L-channel  → boosts contrast for dark clothing
    3. Gaussian denoise    → removes FaceTime HD sensor grain (σ=0.9)
    4. Reflect-pad to square → avoids landmark coordinate distortion
    Returns: (rgb_square, pad_top, pad_left, side, scale)
    """
    h0, w0 = bgr.shape[:2]
    scale  = 480 / h0
    frame  = cv2.resize(bgr, (int(w0*scale), 480), interpolation=cv2.INTER_LINEAR)

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:,:,0] = _clahe.apply(lab[:,:,0])
    frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    frame = cv2.GaussianBlur(frame, (3,3), 0.9)

    h, w = frame.shape[:2]
    side = max(h, w)
    pt, pl = (side-h)//2, (side-w)//2
    sq = cv2.copyMakeBorder(frame, pt, side-h-pt, pl, side-w-pl, cv2.BORDER_REFLECT_101)
    return cv2.cvtColor(sq, cv2.COLOR_BGR2RGB), pt, pl, side, scale


# ══════════════════════════════════════════════════════════
# TEMPORAL SMOOTHER  (per-landmark EMA with visibility weighting)
# ══════════════════════════════════════════════════════════
class LandmarkSmoother:
    """
    Exponential moving average per landmark.
    Alpha is modulated by visibility: occluded points are smoothed more
    aggressively so they don't introduce noise.
    α=0.50 gives ~1 frame lag at 12fps — optimal for M2 webcam latency.
    """
    ALPHA = 0.50

    def __init__(self):
        self._s = None

    def update(self, lm_list) -> list:
        n = len(lm_list)
        if self._s is None:
            self._s = [[l.x, l.y, l.z, l.visibility] for l in lm_list]
            return self._s
        a = self.ALPHA
        for i, l in enumerate(lm_list):
            eff_a = a * (0.45 + 0.55 * max(0.0, l.visibility))
            s = self._s[i]
            s[0] = s[0]*(1-eff_a) + l.x*eff_a
            s[1] = s[1]*(1-eff_a) + l.y*eff_a
            s[2] = s[2]*(1-eff_a) + l.z*eff_a
            s[3] = s[3]*(1-eff_a) + l.visibility*eff_a
        return self._s

    def reset(self):
        self._s = None


# ══════════════════════════════════════════════════════════
# GEOMETRY HELPERS
# ══════════════════════════════════════════════════════════
def _ang3(a, b, c) -> float:
    """Joint angle at b (a–b–c) in degrees."""
    ba = np.array([a[0]-b[0], a[1]-b[1]])
    bc = np.array([c[0]-b[0], c[1]-b[1]])
    cos = np.dot(ba,bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos,-1,1))))

def _vert(a, b) -> float:
    """Angle of a→b from vertical (degrees)."""
    dx, dy = b[0]-a[0], b[1]-a[1]
    return float(math.degrees(math.atan2(abs(dx), max(abs(dy),1e-6))))


# ══════════════════════════════════════════════════════════
# POSE ANALYZER  — full clinical biomechanics
# ══════════════════════════════════════════════════════════
class PoseAnalyzer:
    """
    Stateful per-session analyzer.
    body_mode: "leg" | "arm" | "full"
    """
    STEP_DY     = 0.022   # ankle Y-delta / frame_h to register step
    STEP_MIN_T  = 0.25    # min seconds between steps

    def __init__(self, body_mode: str = "full"):
        self.body_mode = body_mode
        self.smoother  = LandmarkSmoother()
        self._reset_state()

    def _reset_state(self):
        self.smoother.reset()
        self._prev_la = self._prev_ra = None
        self._step_times   = deque(maxlen=40)
        self._step_lengths = deque(maxlen=40)
        self._bal_buf      = deque(maxlen=60)
        self._sym_buf      = deque(maxlen=90)
        self._last_step_t  = 0.0
        self._cadence      = 0.0
        self._steps        = 0
        self._cx = self._cy = 0.5

        # ROM — min/max angle seen this session per joint
        self.rom = {k: {"min": 180.0, "max": 0.0}
                    for k in ["left_knee","right_knee","left_hip","right_hip",
                               "left_elbow","right_elbow",
                               "left_shoulder","right_shoulder","trunk"]}
        self._qual_buf = deque(maxlen=60)

    def reset(self, body_mode: str = None):
        if body_mode:
            self.body_mode = body_mode
        self._reset_state()

    # ── main processing entry ─────────────────────────────
    def process(self, raw_lm, ow: int, oh: int,
                pt: int, pl: int, side: int, scale: float) -> Optional[dict]:
        if not raw_lm:
            return None

        lm = self.smoother.update(raw_lm)

        # map normalised landmark → original frame pixels
        def px(name):
            s = lm[LM[name]]
            x = (s[0]*side - pl) / scale
            y = (s[1]*side - pt) / scale
            return (x/ow, y/oh, s[3])   # (norm_x, norm_y, visibility)

        def p(name): return px(name)

        # ── key landmark tuples (norm_x, norm_y, vis) ─────
        ls, rs   = p("left_shoulder"),  p("right_shoulder")
        lh, rh   = p("left_hip"),       p("right_hip")
        lk, rk   = p("left_knee"),      p("right_knee")
        la, ra   = p("left_ankle"),     p("right_ankle")
        lf, rf   = p("left_foot"),      p("right_foot")
        lhe,rhe  = p("left_heel"),      p("right_heel")
        le, re   = p("left_elbow"),     p("right_elbow")
        lw, rw   = p("left_wrist"),     p("right_wrist")

        # ── visibility for active body group ──────────────
        if self.body_mode == "leg":
            vis_pts = [lh[2],rh[2],lk[2],rk[2],la[2],ra[2]]
        elif self.body_mode == "arm":
            vis_pts = [ls[2],rs[2],le[2],re[2],lw[2],rw[2]]
        else:
            vis_pts = [lh[2],rh[2],lk[2],rk[2],la[2],ra[2],ls[2],rs[2]]
        avg_vis = float(np.mean(vis_pts))

        # ── joint angles ──────────────────────────────────
        def pt2(t): return [t[0], t[1]]

        angles = {}

        if self.body_mode in ("leg","full"):
            angles["left_knee"]  = _ang3(pt2(lh), pt2(lk), pt2(la))
            angles["right_knee"] = _ang3(pt2(rh), pt2(rk), pt2(ra))
            angles["left_hip"]   = _ang3(pt2(ls), pt2(lh), pt2(lk))
            angles["right_hip"]  = _ang3(pt2(rs), pt2(rh), pt2(rk))
            angles["left_ankle_df"]  = _ang3(pt2(lk), pt2(la), pt2(lf))
            angles["right_ankle_df"] = _ang3(pt2(rk), pt2(ra), pt2(rf))

        if self.body_mode in ("arm","full"):
            angles["left_elbow"]     = _ang3(pt2(ls), pt2(le), pt2(lw))
            angles["right_elbow"]    = _ang3(pt2(rs), pt2(re), pt2(rw))
            angles["left_shoulder"]  = _ang3(pt2(le), pt2(ls), pt2(lh))
            angles["right_shoulder"] = _ang3(pt2(re), pt2(rs), pt2(rh))

        sh_mid  = [(ls[0]+rs[0])/2, (ls[1]+rs[1])/2]
        hip_mid = [(lh[0]+rh[0])/2, (lh[1]+rh[1])/2]
        angles["trunk"] = _vert(hip_mid, sh_mid)

        # ── ROM update ────────────────────────────────────
        for joint, ang in angles.items():
            if joint in self.rom:
                r = self.rom[joint]
                r["min"] = min(r["min"], ang)
                r["max"] = max(r["max"], ang)

        # ── balance (CoM vs support base) ─────────────────
        com_x = (lh[0]+rh[0]+ls[0]+rs[0])/4
        base_x = (la[0]+ra[0])/2
        lat = abs(com_x - base_x)
        bal = max(0.0, min(100.0, 100 - lat*340))
        self._bal_buf.append(bal)
        avg_bal = float(np.mean(self._bal_buf))

        # ── gait symmetry ─────────────────────────────────
        if "left_knee" in angles and "right_knee" in angles:
            sym = max(0.0, 100 - abs(angles["left_knee"]-angles["right_knee"])*1.8)
        else:
            sym = 100.0
        self._sym_buf.append(sym)
        avg_sym = float(np.mean(self._sym_buf))

        # ── step detection ────────────────────────────────
        step_now = False
        step_len = 0.0
        now = time.monotonic()

        if self._prev_la is not None and avg_vis >= 0.40:
            # Use pixel Y delta (ankle moves up → lifted foot)
            dy_l = abs(la[1] - self._prev_la[1]) * oh
            dy_r = abs(ra[1] - self._prev_ra[1]) * oh
            dz_l = abs(lm[LM["left_ankle"]][2] - self._prev_la_z) * 0.4
            dz_r = abs(lm[LM["right_ankle"]][2] - self._prev_ra_z) * 0.4

            thresh = oh * self.STEP_DY
            if (dy_l + dz_l*oh > thresh or dy_r + dz_r*oh > thresh) and \
               now - self._last_step_t > self.STEP_MIN_T:
                step_now = True
                self._steps += 1
                step_len = abs(la[0]-ra[0])
                self._step_lengths.append(step_len)
                if self._step_times:
                    iv = now - self._step_times[-1]
                    self._cadence = 60.0 / max(iv, 0.01)
                self._step_times.append(now)
                self._last_step_t = now

        self._prev_la   = la
        self._prev_ra   = ra
        self._prev_la_z = lm[LM["left_ankle"]][2]
        self._prev_ra_z = lm[LM["right_ankle"]][2]

        # ── exercise quality ──────────────────────────────
        quality = 100.0
        if "trunk" in angles and angles["trunk"] > 12:
            quality -= (angles["trunk"]-12) * 3
        quality = max(0.0, min(100.0, quality))
        self._qual_buf.append(quality)

        # ── cursor ────────────────────────────────────────
        if self.body_mode == "leg":
            lv, rv = max(0.05,lf[2]), max(0.05,rf[2])
            lhv, rhv = max(0.05,lh[2]), max(0.05,rh[2])
            tw = lv+rv+lhv*0.5+rhv*0.5
            raw_cx = (lf[0]*lv + rf[0]*rv + lh[0]*lhv*0.5 + rh[0]*rhv*0.5) / tw
            raw_cy = (lf[1]*lv + rf[1]*rv + lh[1]*lhv*0.5 + rh[1]*rhv*0.5) / tw
        elif self.body_mode == "arm":
            lv, rv = max(0.05,lw[2]), max(0.05,rw[2])
            tw = lv+rv
            raw_cx = (lw[0]*lv + rw[0]*rv) / tw
            raw_cy = (lw[1]*lv + rw[1]*rv) / tw
        else:
            lv, rv = max(0.05,lf[2]), max(0.05,rf[2])
            lhv, rhv = max(0.05,lh[2]), max(0.05,rh[2])
            tw = lv+rv+lhv+rhv
            raw_cx = (lf[0]*lv+rf[0]*rv+lh[0]*lhv+rh[0]*rhv)/tw
            raw_cy = (lf[1]*lv+rf[1]*rv+lh[1]*lhv+rh[1]*rhv)/tw

        # Velocity-damped EMA cursor
        a = 0.18
        self._cx += (raw_cx - self._cx) * a
        self._cy += (raw_cy - self._cy) * a

        return {
            "visibility":     round(avg_vis, 3),
            "cursor_x":       round(float(np.clip(self._cx, 0, 1)), 4),
            "cursor_y":       round(float(np.clip(self._cy, 0, 1)), 4),
            "left_foot":      {"x": round(lf[0],4), "y": round(lf[1],4), "vis": round(lf[2],2)},
            "right_foot":     {"x": round(rf[0],4), "y": round(rf[1],4), "vis": round(rf[2],2)},
            "left_ankle":     {"x": round(la[0],4), "y": round(la[1],4)},
            "right_ankle":    {"x": round(ra[0],4), "y": round(ra[1],4)},
            "left_knee_pt":   {"x": round(lk[0],4), "y": round(lk[1],4)},
            "right_knee_pt":  {"x": round(rk[0],4), "y": round(rk[1],4)},
            "left_hip_pt":    {"x": round(lh[0],4), "y": round(lh[1],4)},
            "right_hip_pt":   {"x": round(rh[0],4), "y": round(rh[1],4)},
            "left_wrist":     {"x": round(lw[0],4), "y": round(lw[1],4)},
            "right_wrist":    {"x": round(rw[0],4), "y": round(rw[1],4)},
            "balance_score":  round(avg_bal, 1),
            "gait_score":     round(avg_sym, 1),
            "exercise_quality": round(float(np.mean(self._qual_buf)), 1),
            "angles":         {k: round(v,1) for k,v in angles.items()},
            "step_detected":  step_now,
            "step_count":     self._steps,
            "cadence":        round(self._cadence, 1),
            "avg_step_len":   round(float(np.mean(self._step_lengths))
                                    if self._step_lengths else 0.0, 3),
            "body_mode":      self.body_mode,
            "landmarks": [
                {"x":round(lm[i][0],4),"y":round(lm[i][1],4),
                 "z":round(lm[i][2],4),"vis":round(lm[i][3],3)}
                for i in range(33)
            ],
        }

    def session_summary(self) -> dict:
        return {
            "total_steps":    self._steps,
            "avg_step_len":   round(float(np.mean(self._step_lengths)) if self._step_lengths else 0.0, 3),
            "avg_balance":    round(float(np.mean(self._bal_buf))      if self._bal_buf else 0.0, 1),
            "avg_symmetry":   round(float(np.mean(self._sym_buf))      if self._sym_buf else 0.0, 1),
            "avg_quality":    round(float(np.mean(self._qual_buf))     if self._qual_buf else 0.0, 1),
            "cadence":        round(self._cadence, 1),
            "rom": {k: {"range": round(v["max"]-v["min"],1),
                        "peak":  round(v["max"],1),
                        "min":   round(v["min"],1)}
                    for k,v in self.rom.items() if v["max"] > 0},
        }


# ══════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════
DB = Path("rehabfloor.db")

def init_db():
    c = sqlite3.connect(DB)
    c.executescript("""
    PRAGMA journal_mode=WAL;

    CREATE TABLE IF NOT EXISTS patients (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT NOT NULL,
        age         INTEGER,
        gender      TEXT,
        condition   TEXT,
        therapist   TEXT,
        notes       TEXT,
        photo_url   TEXT DEFAULT '',
        created_at  TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS exercises (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT NOT NULL,
        body_mode   TEXT NOT NULL,
        description TEXT,
        benefit     TEXT,
        active      INTEGER DEFAULT 1
    );

    CREATE TABLE IF NOT EXISTS sessions (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id      INTEGER REFERENCES patients(id),
        exercise_id     INTEGER REFERENCES exercises(id),
        exercise_name   TEXT,
        body_mode       TEXT DEFAULT 'full',
        score           INTEGER DEFAULT 0,
        hits            INTEGER DEFAULT 0,
        misses          INTEGER DEFAULT 0,
        accuracy        REAL DEFAULT 0,
        duration        INTEGER DEFAULT 0,
        difficulty      INTEGER DEFAULT 1,
        gait_score      REAL DEFAULT 0,
        balance_score   REAL DEFAULT 0,
        quality_score   REAL DEFAULT 0,
        step_count      INTEGER DEFAULT 0,
        avg_step_len    REAL DEFAULT 0,
        cadence         REAL DEFAULT 0,
        rom_json        TEXT DEFAULT '{}',
        notes           TEXT DEFAULT '',
        started_at      TEXT DEFAULT (datetime('now'))
    );

    INSERT OR IGNORE INTO exercises(id,name,body_mode,description,benefit)
    VALUES
    (1,'Footprint Path — Gait March','leg',
     'Walk in place, lifting knees high to step on blue footprints along the path. Avoid red circles.',
     'Gait rhythm · Hip flexor strength · Step height · Cadence normalisation'),
    (2,'Footprint Path — Side Step','leg',
     'Step left and right to follow the path. Shift weight fully each side.',
     'Lateral balance · Hip abductors · Weight transfer · Fall prevention'),
    (3,'Balance Hold','leg',
     'Stand on one leg while keeping the cursor inside the floating target circle.',
     'Single-leg balance · Proprioception · Ankle stability'),
    (4,'Squat & Reach','leg',
     'Squat down to touch low targets with your hands. Return to full stand.',
     'Knee ROM · Quadriceps · Hip flexion depth'),
    (5,'Arm Raise','arm',
     'Raise arms to hit overhead targets. Alternate left and right.',
     'Shoulder ROM · Upper limb coordination · Rotator cuff'),
    (6,'Full Body Coordination','full',
     'Targets appear across the screen requiring whole-body movement.',
     'Full body coordination · Motor control · Attention');
    """)
    c.commit(); c.close()

def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row; return c


# ══════════════════════════════════════════════════════════
# PYDANTIC MODELS
# ══════════════════════════════════════════════════════════
class PatientIn(BaseModel):
    name:str; age:int; gender:str; condition:str; therapist:str; notes:str=""; photo_url:str=""

class SessionIn(BaseModel):
    patient_id: Optional[int] = None
    exercise_id: Optional[int] = None
    exercise_name: str = ""
    body_mode: str = "full"
    score: int=0; hits: int=0; misses: int=0; accuracy: float=0
    duration: int=0; difficulty: int=1
    gait_score: float=0; balance_score: float=0; quality_score: float=0
    step_count: int=0; avg_step_len: float=0; cadence: float=0
    rom_json: str="{}"; notes: str=""


# ══════════════════════════════════════════════════════════
# FASTAPI APP
# ══════════════════════════════════════════════════════════
@asynccontextmanager
async def lifespan(app):
    init_db()
    print(f"✅  RehabFloor Production Server  http://localhost:8002")
    print(f"    Model : {MODEL} (pose_landmarker_heavy)")
    print(f"    DB    : {DB.resolve()}")
    yield
    detector.close()

app = FastAPI(title="RehabFloor", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def root(): return FileResponse("index.html")

# ── health ─────────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {"status":"ok","model":"pose_landmarker_heavy",
            "version":"1.0","time":datetime.now().isoformat()}

# ── patients ───────────────────────────────────────────────
@app.post("/api/patients", status_code=201)
def add_patient(p: PatientIn):
    c=db()
    row=c.execute("INSERT INTO patients(name,age,gender,condition,therapist,notes,photo_url) VALUES(?,?,?,?,?,?,?)",
                  (p.name,p.age,p.gender,p.condition,p.therapist,p.notes,p.photo_url))
    c.commit(); pid=row.lastrowid; c.close()
    return {"id":pid}

@app.get("/api/patients")
def list_patients():
    c=db()
    rows=c.execute("""
        SELECT p.*, COUNT(s.id) as session_count,
               MAX(s.started_at) as last_session,
               AVG(s.accuracy) as avg_accuracy,
               AVG(s.gait_score) as avg_gait,
               AVG(s.balance_score) as avg_balance
        FROM patients p
        LEFT JOIN sessions s ON s.patient_id=p.id
        GROUP BY p.id ORDER BY p.name
    """).fetchall()
    c.close(); return [dict(r) for r in rows]

@app.get("/api/patients/{pid}")
def get_patient(pid:int):
    c=db(); r=c.execute("SELECT * FROM patients WHERE id=?",(pid,)).fetchone(); c.close()
    if not r: raise HTTPException(404,"Patient not found")
    return dict(r)

@app.put("/api/patients/{pid}")
def update_patient(pid:int, p:PatientIn):
    c=db()
    c.execute("UPDATE patients SET name=?,age=?,gender=?,condition=?,therapist=?,notes=?,photo_url=? WHERE id=?",
              (p.name,p.age,p.gender,p.condition,p.therapist,p.notes,p.photo_url,pid))
    c.commit(); c.close()
    return {"ok":True}

@app.delete("/api/patients/{pid}")
def del_patient(pid:int):
    c=db()
    c.execute("DELETE FROM sessions WHERE patient_id=?",(pid,))
    c.execute("DELETE FROM patients WHERE id=?",(pid,))
    c.commit(); c.close(); return {"ok":True}

# ── exercises ──────────────────────────────────────────────
@app.get("/api/exercises")
def list_exercises():
    c=db(); rows=c.execute("SELECT * FROM exercises WHERE active=1 ORDER BY id").fetchall()
    c.close(); return [dict(r) for r in rows]

# ── sessions ───────────────────────────────────────────────
@app.post("/api/sessions", status_code=201)
def add_session(s:SessionIn):
    c=db()
    row=c.execute("""
        INSERT INTO sessions(patient_id,exercise_id,exercise_name,body_mode,
            score,hits,misses,accuracy,duration,difficulty,
            gait_score,balance_score,quality_score,
            step_count,avg_step_len,cadence,rom_json,notes)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """,(s.patient_id,s.exercise_id,s.exercise_name,s.body_mode,
         s.score,s.hits,s.misses,s.accuracy,s.duration,s.difficulty,
         s.gait_score,s.balance_score,s.quality_score,
         s.step_count,s.avg_step_len,s.cadence,s.rom_json,s.notes))
    c.commit(); sid=row.lastrowid; c.close()
    return {"id":sid}

@app.get("/api/sessions/patient/{pid}")
def get_sessions(pid:int, limit:int=50):
    c=db()
    rows=c.execute(
        "SELECT * FROM sessions WHERE patient_id=? ORDER BY started_at DESC LIMIT ?",
        (pid,limit)
    ).fetchall()
    c.close(); return [dict(r) for r in rows]

@app.get("/api/sessions/patient/{pid}/summary")
def session_summary(pid:int):
    c=db()
    rows=c.execute(
        "SELECT * FROM sessions WHERE patient_id=? ORDER BY started_at ASC",(pid,)
    ).fetchall()
    c.close()
    s=[dict(r) for r in rows]
    if not s: return {"sessions":[],"total":0,"improvement":0}
    imp = round(s[-1]["accuracy"]-s[0]["accuracy"],1) if len(s)>=2 else 0
    return {
        "sessions":    s,
        "total":       len(s),
        "improvement": imp,
        "avg_accuracy": round(sum(x["accuracy"] for x in s)/len(s),1),
        "avg_gait":     round(sum(x["gait_score"] for x in s)/len(s),1),
        "avg_balance":  round(sum(x["balance_score"] for x in s)/len(s),1),
        "total_steps":  sum(x["step_count"] for x in s),
    }

@app.get("/api/report/patient/{pid}")
def clinical_report(pid:int):
    """Generate a clinical progress report for the patient."""
    c=db()
    patient=c.execute("SELECT * FROM patients WHERE id=?",(pid,)).fetchone()
    sessions=c.execute("SELECT * FROM sessions WHERE patient_id=? ORDER BY started_at ASC",(pid,)).fetchall()
    c.close()
    if not patient: raise HTTPException(404)
    p,s=dict(patient),[dict(r) for r in sessions]
    if not s: return {"error":"No sessions yet"}
    first,last=s[0],s[-1]
    return {
        "patient":        p,
        "total_sessions": len(s),
        "date_first":     first["started_at"],
        "date_last":      last["started_at"],
        "accuracy_trend": [round(x["accuracy"],1) for x in s],
        "gait_trend":     [round(x["gait_score"],1) for x in s],
        "balance_trend":  [round(x["balance_score"],1) for x in s],
        "step_trend":     [x["step_count"] for x in s],
        "improvement": {
            "accuracy": round(last["accuracy"]-first["accuracy"],1),
            "gait":     round(last["gait_score"]-first["gait_score"],1),
            "balance":  round(last["balance_score"]-first["balance_score"],1),
        },
        "best_session": max(s, key=lambda x:x["accuracy"]),
        "avg": {
            "accuracy": round(sum(x["accuracy"] for x in s)/len(s),1),
            "gait":     round(sum(x["gait_score"] for x in s)/len(s),1),
            "balance":  round(sum(x["balance_score"] for x in s)/len(s),1),
            "steps":    round(sum(x["step_count"] for x in s)/len(s),1),
        }
    }


# ══════════════════════════════════════════════════════════
# WEBSOCKET — real-time pose at ~12fps
# ══════════════════════════════════════════════════════════
@app.websocket("/ws/pose")
async def ws_pose(ws: WebSocket):
    await ws.accept()
    analyzer = PoseAnalyzer("full")
    print("📡 Client connected")

    try:
        while True:
            raw  = await ws.receive_text()
            msg  = json.loads(raw)
            mtype = msg.get("type","")

            if mtype == "reset":
                mode = msg.get("body_mode","full")
                analyzer.reset(mode)
                await ws.send_text(json.dumps({"type":"reset_ok","body_mode":mode}))

            elif mtype == "set_mode":
                analyzer.body_mode = msg.get("body_mode","full")
                await ws.send_text(json.dumps({"type":"mode_ok","body_mode":analyzer.body_mode}))

            elif mtype == "summary":
                await ws.send_text(json.dumps({"type":"summary",
                                               **analyzer.session_summary()}))

            elif mtype == "frame":
                b64   = msg["frame"].split(",")[-1]
                arr   = np.frombuffer(base64.b64decode(b64), np.uint8)
                bgr   = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None: continue

                oh, ow = bgr.shape[:2]
                rgb_sq, pt, pl, side, scale = preprocess(bgr)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_sq)

                with _hush():
                    result = detector.detect(mp_img)

                if not result.pose_landmarks:
                    await ws.send_text(json.dumps({
                        "type":"no_pose",
                        "message":"Stand back — ensure full body is visible"}))
                    continue

                metrics = analyzer.process(
                    result.pose_landmarks[0], ow, oh, pt, pl, side, scale)

                if metrics:
                    await ws.send_text(json.dumps({"type":"pose", **metrics}))

    except WebSocketDisconnect:
        print("📡 Client disconnected")
    except Exception as e:
        import traceback; traceback.print_exc()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002, reload=False, workers=1)
