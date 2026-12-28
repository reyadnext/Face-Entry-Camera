#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Face Entry Camera v1.2.0
IP ক্যামেরা / ওয়েবক্যামের সামনে কেউ এলে ফেস চিনে নাম + সময়সহ এন্ট্রি লগ রাখে।

চালানো:  python app.py   (অথবা Windows-এ start.bat ডাবল-ক্লিক)
ব্রাউজার: http://localhost:5000   লগইন: admin / admin123 (Settings থেকে বদলানো যায়)
"""
import csv
import hashlib
import html
import io
import json
import os
import secrets
import sqlite3
import threading
import time
import urllib.request
import webbrowser
from datetime import datetime, date
from functools import wraps

import cv2
import numpy as np
from flask import (Flask, Response, redirect, request, send_from_directory,
                   session, url_for, jsonify)
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FACES_DIR = os.path.join(DATA_DIR, "faces")
SNAP_DIR = os.path.join(DATA_DIR, "snapshots")
DB_PATH = os.path.join(DATA_DIR, "face_entry.db")
CONFIG_PATH = os.path.join(DATA_DIR, "config.json")
FACE_SIZE = 200

os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(SNAP_DIR, exist_ok=True)
# RTSP স্ট্রিম TCP দিয়ে নিলে ছবি ভাঙে কম
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

# ---------------------------------------------------------------- config
DEFAULT_CONFIG = {
    "camera_source": "0",          # "0" = ওয়েবক্যাম, অথবা rtsp://user:pass@192.168.1.10:554/...
    "cooldown_minutes": 5,         # একই ব্যক্তির আবার এন্ট্রি হতে এত মিনিট অপেক্ষা
    "threshold": 75,
    "detect_threshold": 0.65,  # মুখ ধরার সংবেদনশীলতা (0.5-0.9; কম = ছোট মুখও ধরে)               # LBPH দূরত্ব; কম = কড়া মিল, বেশি = সহজে চেনে
    "log_unknown": True,           # অচেনা মুখও এন্ট্রি লগে রাখবে কিনা
    "admin_password_hash": "",     # প্রথম চালুতে admin123 বসে
    "secret_key": "",
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    changed = False
    if not cfg["admin_password_hash"]:
        cfg["admin_password_hash"] = generate_password_hash("admin123")
        changed = True
    if not cfg["secret_key"]:
        cfg["secret_key"] = secrets.token_hex(32)
        changed = True
    if changed:
        save_config(cfg)
    return cfg


def save_config(cfg):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


CONFIG = load_config()

# ---------------------------------------------------------------- database
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS persons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            note TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER,
            name_snapshot TEXT NOT NULL,
            entry_time TEXT NOT NULL,
            photo_path TEXT DEFAULT '',
            distance REAL,
            camera_id INTEGER,
            camera_name TEXT DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_entries_time ON entries(entry_time);
        CREATE TABLE IF NOT EXISTS cameras (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            source TEXT NOT NULL,
            enabled INTEGER DEFAULT 1,
            created_at TEXT NOT NULL
        );
    """)
    # পুরনো ডেটাবেসে নতুন কলাম যোগ (v1.1 মাইগ্রেশন)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(entries)")]
    if "camera_id" not in cols:
        conn.execute("ALTER TABLE entries ADD COLUMN camera_id INTEGER")
    if "camera_name" not in cols:
        conn.execute("ALTER TABLE entries ADD COLUMN camera_name TEXT DEFAULT ''")
    # প্রথমবার: আগের একক ক্যামেরা সেটিং থেকে প্রথম ক্যামেরা তৈরি
    if conn.execute("SELECT COUNT(*) FROM cameras").fetchone()[0] == 0:
        conn.execute(
            "INSERT INTO cameras(name, source, enabled, created_at) VALUES(?,?,1,?)",
            ("ক্যামেরা ১", str(CONFIG.get("camera_source", "0")),
             datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()


def list_cameras():
    conn = get_db()
    rows = conn.execute("SELECT * FROM cameras ORDER BY id").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def person_names():
    conn = get_db()
    rows = conn.execute("SELECT id, name FROM persons").fetchall()
    conn.close()
    return {r["id"]: r["name"] for r in rows}


def sample_count(person_id):
    folder = os.path.join(FACES_DIR, str(person_id))
    if not os.path.isdir(folder):
        return 0
    return len([f for f in os.listdir(folder) if f.lower().endswith(".jpg")])


# ---------------------------------------------------------------- recognizer
CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_recognizer = None
_recognizer_lock = threading.Lock()
_trained_person_ids = set()


# YuNet: ছোট/দূরের মুখও ধরে, ভুল বাক্স কম। মডেল প্রথমবার অটো-ডাউনলোড হয়
# (232KB, sha256 যাচাইসহ); ইন্টারনেট না থাকলে Haar দিয়ে চলবে।
YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/"
             "main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_PATH = os.path.join(DATA_DIR, "models", "face_detection_yunet.onnx")
_yunet_local = threading.local()
_yunet_next_try = [0.0]
_yunet_lock = threading.Lock()


def _ensure_yunet_model():
    if os.path.exists(YUNET_PATH):
        return True
    if time.time() < _yunet_next_try[0]:
        return False
    with _yunet_lock:
        if os.path.exists(YUNET_PATH):
            return True
        try:
            os.makedirs(os.path.dirname(YUNET_PATH), exist_ok=True)
            tmp = YUNET_PATH + ".tmp"
            urllib.request.urlretrieve(YUNET_URL, tmp)
            digest = hashlib.sha256(open(tmp, "rb").read()).hexdigest()
            if digest != YUNET_SHA256:
                os.remove(tmp)
                raise ValueError("model checksum mismatch")
            os.replace(tmp, YUNET_PATH)
            print("YuNet face model downloaded")
            return True
        except Exception as exc:
            print("YuNet download failed, using Haar:", exc)
            _yunet_next_try[0] = time.time() + 60
            return False


def detect_faces(img):
    """রঙিন বা গ্রে ছবি থেকে [(x, y, w, h), ...] মুখের বাক্স ফেরত দেয়।"""
    if img is None:
        return []
    color = img if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = color.shape[:2]
    if _ensure_yunet_model():
        try:
            detector = getattr(_yunet_local, "detector", None)
            if detector is None:
                detector = cv2.FaceDetectorYN.create(
                    YUNET_PATH, "", (320, 320), 0.65, 0.3, 5000)
                _yunet_local.detector = detector
            detector.setInputSize((w, h))
            detector.setScoreThreshold(
                float(CONFIG.get("detect_threshold", 0.65)))
            _, faces = detector.detect(color)
            boxes = []
            if faces is not None:
                for f in faces:
                    x, y, fw, fh = (int(f[0]), int(f[1]), int(f[2]), int(f[3]))
                    x, y = max(0, x), max(0, y)
                    fw, fh = min(fw, w - x), min(fh, h - y)
                    if fw >= 20 and fh >= 20:
                        boxes.append((x, y, fw, fh))
            return boxes
        except Exception:
            pass
    gray = cv2.equalizeHist(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
    return [tuple(int(v) for v in box) for box in
            CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                     minSize=(40, 40))]


def train_recognizer():
    """data/faces/<person_id>/*.jpg থেকে LBPH মডেল ট্রেইন করে।"""
    global _recognizer, _trained_person_ids
    images, labels = [], []
    if os.path.isdir(FACES_DIR):
        for pid in os.listdir(FACES_DIR):
            folder = os.path.join(FACES_DIR, pid)
            if not pid.isdigit() or not os.path.isdir(folder):
                continue
            for fn in sorted(os.listdir(folder)):
                if not fn.lower().endswith(".jpg"):
                    continue
                img = cv2.imread(os.path.join(folder, fn), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                images.append(cv2.resize(img, (FACE_SIZE, FACE_SIZE)))
                labels.append(int(pid))
    with _recognizer_lock:
        if images:
            rec = cv2.face.LBPHFaceRecognizer_create()
            rec.train(images, np.array(labels))
            _recognizer = rec
            _trained_person_ids = set(labels)
        else:
            _recognizer = None
            _trained_person_ids = set()
    return len(images)


def recognize(face_gray):
    """(person_id বা None, distance) ফেরত দেয়। distance কম = ভালো মিল।"""
    with _recognizer_lock:
        rec = _recognizer
    if rec is None:
        return None, None
    face = cv2.GaussianBlur(cv2.resize(face_gray, (FACE_SIZE, FACE_SIZE)), (3, 3), 0)
    label, distance = rec.predict(face)
    if distance <= float(CONFIG["threshold"]):
        return int(label), float(distance)
    return None, float(distance)


def log_entry(person_id, name, frame, distance, camera_id=None, camera_name=""):
    now = datetime.now()
    ts = now.strftime("%Y-%m-%d %H:%M:%S")
    fname = "{}_{}_{}_{}.jpg".format(now.strftime("%Y%m%d_%H%M%S"),
                                     person_id if person_id else "unknown",
                                     camera_id if camera_id else 0,
                                     secrets.token_hex(3))
    cv2.imwrite(os.path.join(SNAP_DIR, fname), frame)
    conn = get_db()
    conn.execute(
        "INSERT INTO entries(person_id, name_snapshot, entry_time, photo_path,"
        " distance, camera_id, camera_name) VALUES(?,?,?,?,?,?,?)",
        (person_id, name, ts, fname, distance, camera_id, camera_name))
    conn.commit()
    conn.close()
    return ts


# ---------------------------------------------------------------- camera
def placeholder_frame(text="Camera not connected"):
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)
    cv2.putText(frame, text, (40, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (200, 200, 200), 2)
    cv2.putText(frame, "Cameras page-e source check korun", (40, 275),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
    return frame


class Camera:
    """ব্যাকগ্রাউন্ড থ্রেডে ক্যামেরা পড়ে, ফেস চেনে, এন্ট্রি লগ করে।"""

    def __init__(self, cam_id=0, name="", source="0"):
        self.cam_id = cam_id
        self.name = name
        self.source = source
        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.raw_frame = None
        self.connected = False
        self.last_error = ""
        self._stop = threading.Event()
        self._thread = None
        self._last_entry = {}      # key -> epoch, cooldown-এর জন্য
        self._seen_streak = {}     # key -> পরপর কত ফ্রেমে দেখা গেছে

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self.connected = False

    def _open(self, source):
        if str(source).strip().isdigit():
            cap = cv2.VideoCapture(int(source))
        else:
            cap = cv2.VideoCapture(str(source).strip(), cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        names = person_names()
        names_refresh = time.time()
        while not self._stop.is_set():
            source = self.source
            cap = self._open(source)
            if not cap.isOpened():
                self.connected = False
                self.last_error = "ক্যামেরা খোলা যাচ্ছে না: {}".format(source)
                self._set_frame(placeholder_frame())
                cap.release()
                self._stop.wait(3)
                continue
            self.connected = True
            self.last_error = ""
            fails = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if fails > 30:
                        break
                    self._stop.wait(0.1)
                    continue
                fails = 0
                if time.time() - names_refresh > 10:
                    names = person_names()
                    names_refresh = time.time()
                annotated = self._process(frame, names)
                self._set_frame(annotated, raw=frame)
                self._stop.wait(0.03)
            cap.release()
            self.connected = False
            if not self._stop.is_set():
                self._set_frame(placeholder_frame("Camera disconnected, reconnecting..."))
                self._stop.wait(2)

    def _set_frame(self, frame, raw=None):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.lock:
            if ok:
                self.latest_jpeg = buf.tobytes()
            if raw is not None:
                self.raw_frame = raw.copy()

    def _process(self, frame, names):
        h, w = frame.shape[:2]
        if w > 1280:
            frame = cv2.resize(frame, (1280, int(h * 1280 / w)))
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = detect_faces(frame)
        seen_now = set()
        cooldown = float(CONFIG["cooldown_minutes"]) * 60
        now = time.time()
        for (x, y, fw, fh) in faces:
            crop = gray[y:y + fh, x:x + fw]
            pid, distance = recognize(crop)
            if pid is not None and pid in names:
                key, name, color = pid, names[pid], (0, 200, 0)
            else:
                pid, key, name, color = None, "unknown", "Unknown", (0, 0, 255)
            seen_now.add(key)
            self._seen_streak[key] = self._seen_streak.get(key, 0) + 1
            cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)
            label = name if all(ord(c) < 128 for c in name) else "ID {}".format(key)
            if distance is not None:
                label += " ({:.0f})".format(distance)
            cv2.putText(frame, label, (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            # পরপর ৩ ফ্রেমে দেখা + cooldown পার হলেই এন্ট্রি
            if self._seen_streak[key] >= 3 and \
                    now - self._last_entry.get(key, 0) >= cooldown:
                if pid is not None or CONFIG["log_unknown"]:
                    log_entry(pid, name if pid else "অচেনা (Unknown)",
                              frame, distance, self.cam_id, self.name)
                    self._last_entry[key] = now
        for key in list(self._seen_streak):
            if key not in seen_now:
                del self._seen_streak[key]
        cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
        return frame


class CameraManager:
    """সব চালু ক্যামেরার worker একসাথে চালায়; DB বদলালে sync করে।"""

    def __init__(self):
        self.workers = {}
        self._lock = threading.Lock()

    def sync(self):
        desired = {c["id"]: c for c in list_cameras() if c["enabled"]}
        with self._lock:
            for cam_id in list(self.workers):
                worker = self.workers[cam_id]
                want = desired.get(cam_id)
                if want is None or want["source"] != worker.source \
                        or want["name"] != worker.name:
                    worker.stop()
                    del self.workers[cam_id]
            for cam_id, cam in desired.items():
                if cam_id not in self.workers:
                    worker = Camera(cam_id, cam["name"], cam["source"])
                    worker.start()
                    self.workers[cam_id] = worker

    def get(self, cam_id):
        return self.workers.get(cam_id)

    def first(self):
        for cam_id in sorted(self.workers):
            return self.workers[cam_id]
        return None

    def counts(self):
        total = len(self.workers)
        online = sum(1 for w in self.workers.values() if w.connected)
        return online, total


manager = CameraManager()


# ---------------------------------------------------------------- web UI
app = Flask(__name__)
app.secret_key = CONFIG["secret_key"]
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

CSS = """
body{font-family:'Segoe UI',system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:0}
nav{background:#1e293b;padding:12px 20px;display:flex;gap:18px;flex-wrap:wrap;align-items:center}
nav b{color:#38bdf8;font-size:18px}
nav a{color:#e2e8f0;text-decoration:none}nav a:hover{color:#38bdf8}
.wrap{max-width:1100px;margin:24px auto;padding:0 16px}
.card{background:#1e293b;border-radius:12px;padding:18px;margin-bottom:18px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px}
.stat{font-size:34px;font-weight:700;color:#38bdf8}
table{width:100%;border-collapse:collapse}th,td{padding:9px;border-bottom:1px solid #334155;text-align:left}
input,select,textarea{background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:8px;padding:9px;width:100%;box-sizing:border-box;margin:5px 0 12px}
button,.btn{background:#0284c7;color:#fff;border:0;border-radius:8px;padding:9px 18px;cursor:pointer;text-decoration:none;display:inline-block}
button:hover,.btn:hover{background:#0369a1}
.danger{background:#b91c1c}.ok{color:#4ade80}.bad{color:#f87171}.muted{color:#94a3b8}
.flash{background:#164e63;border:1px solid #0e7490;padding:11px 15px;border-radius:8px;margin-bottom:14px}
img.live{width:100%;border-radius:12px;background:#000}
img.thumb{width:90px;border-radius:8px}
label{font-size:14px;color:#cbd5e1}
.inline{display:inline}.inline button{padding:5px 12px}
"""


def page(title, body):
    flashes = session.pop("flashes", [])
    flash_html = "".join('<div class="flash">{}</div>'.format(html.escape(f))
                         for f in flashes)
    nav = ""
    if session.get("logged_in"):
        online, total = manager.counts()
        status = ('<span class="ok">● {}/{} ক্যামেরা চলছে</span>'.format(online, total)
                  if online else
                  '<span class="bad">● ক্যামেরা বন্ধ ({}/{})</span>'.format(online, total))
        nav = ("<nav><b>📷 Face Entry</b>"
               '<a href="/">ড্যাশবোর্ড</a><a href="/live">লাইভ ক্যামেরা</a>'
               '<a href="/cameras">ক্যামেরা</a>'
               '<a href="/persons">ব্যক্তি যোগ</a><a href="/entries">এন্ট্রি লগ</a>'
               '<a href="/settings">সেটিংস</a>'
               '<span style="margin-left:auto">{}</span>'
               '<a href="/logout">লগআউট</a></nav>').format(status)
    return ("<!DOCTYPE html><html lang='bn'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>{} - Face Entry</title><style>{}</style></head>"
            "<body>{}<div class='wrap'>{}{}</div></body></html>"
            ).format(html.escape(title), CSS, nav, flash_html, body)


def flash(msg):
    session.setdefault("flashes", []).append(msg)


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if request.form.get("username") == "admin" and check_password_hash(
                CONFIG["admin_password_hash"], request.form.get("password", "")):
            session["logged_in"] = True
            return redirect(url_for("dashboard"))
        flash("ভুল username বা password")
    body = """<div class="card" style="max-width:380px;margin:60px auto">
      <h2>🔑 লগইন</h2><form method="post">
      <label>Username</label><input name="username" value="admin">
      <label>Password</label><input name="password" type="password">
      <button style="width:100%">লগইন করুন</button></form>
      <p class="muted">প্রথমবার: admin / admin123</p></div>"""
    return page("লগইন", body)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def dashboard():
    conn = get_db()
    today = date.today().isoformat()
    stats = {
        "persons": conn.execute("SELECT COUNT(*) c FROM persons").fetchone()["c"],
        "today": conn.execute(
            "SELECT COUNT(*) c FROM entries WHERE entry_time LIKE ?",
            (today + "%",)).fetchone()["c"],
        "total": conn.execute("SELECT COUNT(*) c FROM entries").fetchone()["c"],
        "unknown_today": conn.execute(
            "SELECT COUNT(*) c FROM entries WHERE entry_time LIKE ? AND person_id IS NULL",
            (today + "%",)).fetchone()["c"],
    }
    recent = conn.execute(
        "SELECT * FROM entries ORDER BY id DESC LIMIT 10").fetchall()
    conn.close()
    rows = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(r["name_snapshot"]),
            html.escape(r["camera_name"] or "-"),
            html.escape(r["entry_time"]),
            ('<img class="thumb" src="/snapshot/{}">'.format(r["photo_path"]))
            if r["photo_path"] else "")
        for r in recent) or '<tr><td colspan="4" class="muted">এখনো কোনো এন্ট্রি নেই</td></tr>'
    body = """
    <div class="grid">
      <div class="card"><div class="stat">{persons}</div>নিবন্ধিত ব্যক্তি</div>
      <div class="card"><div class="stat">{today}</div>আজকের এন্ট্রি</div>
      <div class="card"><div class="stat">{unknown_today}</div>আজ অচেনা মুখ</div>
      <div class="card"><div class="stat">{total}</div>মোট এন্ট্রি (সবসময়)</div>
    </div>
    <div class="card"><h3>সর্বশেষ এন্ট্রি</h3>
    <table><tr><th>নাম</th><th>ক্যামেরা</th><th>সময়</th><th>ছবি</th></tr>{rows}</table>
    <p><a class="btn" href="/live">লাইভ ক্যামেরা দেখুন</a>
       <a class="btn" href="/entries">সব এন্ট্রি লগ</a></p></div>
    """.format(rows=rows, **stats)
    return page("ড্যাশবোর্ড", body)


@app.route("/live")
@login_required
def live():
    names = person_names()
    options = "".join('<option value="{}">{}</option>'.format(pid, html.escape(n))
                      for pid, n in sorted(names.items()))
    cams = list_cameras()
    cam_options = "".join(
        '<option value="{}">{}</option>'.format(c["id"], html.escape(c["name"]))
        for c in cams if c["enabled"])
    cards = ""
    for c in cams:
        worker = manager.get(c["id"])
        if not c["enabled"]:
            status = '<span class="muted">● বন্ধ রাখা হয়েছে</span>'
            img = ""
        elif worker and worker.connected:
            status = '<span class="ok">● চলছে</span>'
            img = '<img class="live" src="/video_feed/{}">'.format(c["id"])
        else:
            status = '<span class="bad">● কানেক্ট হচ্ছে না</span>'
            img = '<img class="live" src="/video_feed/{}">'.format(c["id"])
        cards += ('<div class="card"><h3>📹 {} {}</h3>{}</div>'
                  .format(html.escape(c["name"]), status, img))
    if not cams:
        cards = ('<div class="card"><p>কোনো ক্যামেরা যোগ করা হয়নি। '
                 '<a href="/cameras" style="color:#38bdf8">ক্যামেরা পেজে</a> '
                 'গিয়ে যোগ করুন।</p></div>')
    body = """
    {cards}
    <p class="muted">ক্যামেরার সামনে মুখ এলে সবুজ বাক্সে নাম দেখাবে এবং সময় ও
    ক্যামেরার নামসহ এন্ট্রি লগে জমা হবে। অচেনা মুখে লাল বাক্স (Unknown)।</p>
    <div class="card"><h3>ক্যামেরা থেকে মুখের ছবি তোলা (নিবন্ধন)</h3>
    <p class="muted">ব্যক্তিকে ক্যামেরার সামনে দাঁড় করিয়ে বোতাম চাপুন — পরপর ১০টি
    ছবি নেওয়া হবে। ভালো চেনার জন্য মাথা সামান্য ডানে-বামে ঘোরাতে বলুন।
    মোট ২০-৩০টি ছবি হলে সবচেয়ে ভালো চেনে।</p>
    <form method="post" action="/capture">
      <label>ব্যক্তি বাছুন</label><select name="person_id">{options}</select>
      <label>কোন ক্যামেরা থেকে তুলবেন</label>
      <select name="camera_id">{cam_options}</select>
      <button>📸 ১০টি ছবি তুলুন</button></form></div>
    """.format(cards=cards,
               options=options or '<option value="">আগে ব্যক্তি যোগ করুন</option>',
               cam_options=cam_options or '<option value="">ক্যামেরা নেই</option>')
    return page("লাইভ ক্যামেরা", body)


@app.route("/video_feed")
@app.route("/video_feed/<int:cam_id>")
@login_required
def video_feed(cam_id=None):
    worker = manager.get(cam_id) if cam_id else manager.first()

    def gen():
        while True:
            jpeg = None
            if worker is not None:
                with worker.lock:
                    jpeg = worker.latest_jpeg
            if jpeg is None:
                ok, buf = cv2.imencode(".jpg", placeholder_frame())
                jpeg = buf.tobytes()
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            time.sleep(0.08)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


def save_face_sample(person_id, gray, face_box):
    x, y, w, h = face_box
    crop = cv2.GaussianBlur(
        cv2.resize(gray[y:y + h, x:x + w], (FACE_SIZE, FACE_SIZE)), (3, 3), 0)
    folder = os.path.join(FACES_DIR, str(person_id))
    os.makedirs(folder, exist_ok=True)
    fname = "{}_{}.jpg".format(int(time.time() * 1000), secrets.token_hex(2))
    cv2.imwrite(os.path.join(folder, fname), crop)


@app.route("/capture", methods=["POST"])
@login_required
def capture():
    pid = request.form.get("person_id", type=int)
    if not pid or pid not in person_names():
        flash("আগে ব্যক্তি যোগ করুন")
        return redirect(url_for("persons"))
    worker = manager.get(request.form.get("camera_id", type=int)) or manager.first()
    saved = 0
    for _ in range(10):
        frame = None
        if worker is not None:
            with worker.lock:
                frame = None if worker.raw_frame is None else worker.raw_frame.copy()
        if frame is not None:
            gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            faces = detect_faces(frame)
            if len(faces):
                largest = max(faces, key=lambda f: f[2] * f[3])
                save_face_sample(pid, gray, largest)
                saved += 1
        time.sleep(0.35)
    if saved:
        train_recognizer()
        flash("{}টি ছবি নেওয়া হয়েছে। মোট ছবি: {}".format(saved, sample_count(pid)))
    else:
        flash("মুখ পাওয়া যায়নি — ক্যামেরা চলছে কিনা ও মুখ সামনে আছে কিনা দেখুন")
    return redirect(url_for("live"))


@app.route("/persons", methods=["GET", "POST"])
@login_required
def persons():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        if name:
            conn = get_db()
            conn.execute("INSERT INTO persons(name, note, created_at) VALUES(?,?,?)",
                         (name, request.form.get("note", "").strip(),
                          datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
            conn.commit()
            conn.close()
            flash("'{}' যোগ হয়েছে। এখন লাইভ পেজ থেকে ছবি তুলুন বা ছবি আপলোড করুন।".format(name))
        return redirect(url_for("persons"))
    conn = get_db()
    people = conn.execute("SELECT * FROM persons ORDER BY name").fetchall()
    conn.close()
    rows = ""
    for p in people:
        cnt = sample_count(p["id"])
        badge = ('<span class="ok">{}টি ছবি ✓</span>'.format(cnt) if cnt >= 10
                 else '<span class="bad">{}টি ছবি (কমপক্ষে ১০টি দরকার)</span>'.format(cnt))
        rows += """<tr><td><b>{name}</b><br><span class="muted">{note}</span></td>
        <td>{badge}</td>
        <td><form class="inline" method="post" action="/persons/{pid}/upload"
              enctype="multipart/form-data">
            <input type="file" name="photos" multiple accept="image/*"
                   style="width:auto"><button>ছবি আপলোড</button></form></td>
        <td><form class="inline" method="post" action="/persons/{pid}/delete"
              onsubmit="return confirm('মুছে ফেলবেন? এন্ট্রি লগ থেকে যাবে।')">
            <button class="danger">মুছুন</button></form></td></tr>""".format(
            name=html.escape(p["name"]), note=html.escape(p["note"] or ""),
            badge=badge, pid=p["id"])
    body = """
    <div class="card"><h3>➕ নতুন ব্যক্তি যোগ করুন</h3>
    <form method="post"><label>নাম</label><input name="name" required
      placeholder="যেমন: মোঃ রিয়াদ">
    <label>নোট (পদবি/বিভাগ)</label><input name="note" placeholder="ঐচ্ছিক">
    <button>যোগ করুন</button></form></div>
    <div class="card"><h3>নিবন্ধিত ব্যক্তি</h3>
    <table><tr><th>নাম</th><th>মুখের ছবি</th><th>ছবি আপলোড</th><th></th></tr>
    {rows}</table>
    <p class="muted">ছবি আপলোডের ক্ষেত্রে প্রতি ছবিতে একটি করে স্পষ্ট মুখ থাকতে হবে।
    অথবা <a href="/live" style="color:#38bdf8">লাইভ ক্যামেরা</a> থেকে সরাসরি ছবি তুলুন (সবচেয়ে ভালো)।</p></div>
    """.format(rows=rows or '<tr><td colspan="4" class="muted">কেউ নেই</td></tr>')
    return page("ব্যক্তি", body)


@app.route("/persons/<int:pid>/upload", methods=["POST"])
@login_required
def upload_photos(pid):
    if pid not in person_names():
        flash("ব্যক্তি পাওয়া যায়নি")
        return redirect(url_for("persons"))
    saved = failed = 0
    for f in request.files.getlist("photos"):
        data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if img is None:
            failed += 1
            continue
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        faces = detect_faces(img)
        if not len(faces):
            failed += 1
            continue
        save_face_sample(pid, gray, max(faces, key=lambda b: b[2] * b[3]))
        saved += 1
    if saved:
        train_recognizer()
    flash("{}টি ছবি যোগ হয়েছে{}".format(
        saved, ", {}টিতে মুখ পাওয়া যায়নি".format(failed) if failed else ""))
    return redirect(url_for("persons"))


@app.route("/persons/<int:pid>/delete", methods=["POST"])
@login_required
def delete_person(pid):
    conn = get_db()
    conn.execute("DELETE FROM persons WHERE id=?", (pid,))
    conn.commit()
    conn.close()
    folder = os.path.join(FACES_DIR, str(pid))
    if os.path.isdir(folder):
        for fn in os.listdir(folder):
            os.remove(os.path.join(folder, fn))
        os.rmdir(folder)
    train_recognizer()
    flash("ব্যক্তি মুছে ফেলা হয়েছে (পুরনো এন্ট্রি লগ রয়ে গেছে)")
    return redirect(url_for("persons"))


def entry_query(args):
    where, params = [], []
    day = args.get("date", "").strip()
    q = args.get("q", "").strip()
    if day:
        where.append("entry_time LIKE ?")
        params.append(day + "%")
    if q:
        where.append("name_snapshot LIKE ?")
        params.append("%" + q + "%")
    sql = "SELECT * FROM entries"
    if where:
        sql += " WHERE " + " AND ".join(where)
    return sql + " ORDER BY id DESC", params


@app.route("/entries")
@login_required
def entries():
    sql, params = entry_query(request.args)
    conn = get_db()
    rows_db = conn.execute(sql + " LIMIT 500", params).fetchall()
    conn.close()
    rows = ""
    for r in rows_db:
        rows += """<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td>
        <td><form class="inline" method="post" action="/entries/{}/delete">
        <button class="danger">মুছুন</button></form></td></tr>""".format(
            html.escape(r["name_snapshot"]),
            html.escape(r["camera_name"] or "-"),
            html.escape(r["entry_time"]),
            ('<a href="/snapshot/{0}"><img class="thumb" src="/snapshot/{0}"></a>'
             .format(r["photo_path"])) if r["photo_path"] else "", r["id"])
    body = """
    <div class="card"><h3>🗒️ এন্ট্রি লগ (কে, কখন ঢুকল)</h3>
    <form method="get" style="display:flex;gap:10px;flex-wrap:wrap">
      <input type="date" name="date" value="{day}" style="width:auto">
      <input name="q" value="{q}" placeholder="নাম দিয়ে খুঁজুন" style="width:auto">
      <button>খুঁজুন</button>
      <a class="btn" href="/entries/export.csv?date={day}&q={q}">CSV ডাউনলোড</a>
    </form>
    <table><tr><th>নাম</th><th>ক্যামেরা</th><th>এন্ট্রির সময়</th><th>ছবি</th><th></th></tr>{rows}</table>
    </div>""".format(day=html.escape(request.args.get("date", "")),
                     q=html.escape(request.args.get("q", "")),
                     rows=rows or '<tr><td colspan="5" class="muted">কোনো এন্ট্রি নেই</td></tr>')
    return page("এন্ট্রি লগ", body)


@app.route("/entries/export.csv")
@login_required
def entries_csv():
    sql, params = entry_query(request.args)
    conn = get_db()
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Name", "Camera", "Entry Time", "Photo"])
    for r in rows:
        writer.writerow([r["name_snapshot"], r["camera_name"] or "", r["entry_time"], r["photo_path"]])
    return Response("\ufeff" + out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition":
                             "attachment; filename=entry-log.csv"})


@app.route("/entries/<int:eid>/delete", methods=["POST"])
@login_required
def delete_entry(eid):
    conn = get_db()
    conn.execute("DELETE FROM entries WHERE id=?", (eid,))
    conn.commit()
    conn.close()
    return redirect(url_for("entries"))


@app.route("/snapshot/<path:filename>")
@login_required
def snapshot(filename):
    return send_from_directory(SNAP_DIR, os.path.basename(filename))


@app.route("/cameras", methods=["GET", "POST"])
@login_required
def cameras():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        source = request.form.get("source", "").strip()
        if name and source:
            conn = get_db()
            conn.execute(
                "INSERT INTO cameras(name, source, enabled, created_at)"
                " VALUES(?,?,1,?)",
                (name, source, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
            conn.commit()
            conn.close()
            manager.sync()
            flash("'{}' ক্যামেরা যোগ হয়েছে".format(name))
        else:
            flash("ক্যামেরার নাম ও সোর্স দুটোই লাগবে")
        return redirect(url_for("cameras"))
    rows = ""
    for c in list_cameras():
        worker = manager.get(c["id"])
        if not c["enabled"]:
            status = '<span class="muted">● বন্ধ রাখা</span>'
        elif worker and worker.connected:
            status = '<span class="ok">● চলছে</span>'
        else:
            status = '<span class="bad">● কানেক্ট হচ্ছে না</span>'
        rows += """<tr><td><b>{name}</b><br>{status}</td>
        <td><form method="post" action="/cameras/{cid}/edit">
          <input name="name" value="{name}" style="margin:0 0 6px">
          <input name="source" type="password" value="{source}" style="margin:0 0 6px">
          <button>সেভ</button></form></td>
        <td><form class="inline" method="post" action="/cameras/{cid}/toggle">
          <button>{toggle}</button></form>
        <form class="inline" method="post" action="/cameras/{cid}/delete"
          onsubmit="return confirm('ক্যামেরাটা মুছে ফেলবেন? পুরনো এন্ট্রি লগ থেকে যাবে।')">
          <button class="danger">মুছুন</button></form></td></tr>""".format(
            name=html.escape(c["name"]), status=status, cid=c["id"],
            source=html.escape(c["source"], quote=True),
            toggle="বন্ধ করুন" if c["enabled"] else "চালু করুন")
    body = """
    <div class="card"><h3>➕ নতুন ক্যামেরা যোগ করুন</h3>
    <p class="muted">NVR থেকে নিলে: IP-তে <b>NVR-এর IP</b>, username/password-এ
    <b>NVR-এর</b> তথ্য, Channel-এ ওই ক্যামেরার নম্বর। প্রতিটা দরজার ক্যামেরার জন্য
    আলাদা করে যোগ করুন (Channel বদলে বদলে) — সবগুলো একসাথে চলবে।
    Dahua ক্যামেরার ডিফল্ট IP সাধারণত <b>192.168.1.108</b>।</p>
    <label>ক্যামেরার ব্র্যান্ড</label>
    <select id="cam_brand">
      <option value="dahua" selected>Dahua</option>
      <option value="hikvision">Hikvision</option>
      <option value="generic">অন্যান্য / সাধারণ</option>
    </select>
    <label>IP (NVR থেকে নিলে NVR-এর IP)</label>
    <input id="cam_ip" placeholder="192.168.1.108">
    <label>Username</label><input id="cam_user" value="admin">
    <label>Password</label><input id="cam_pass" type="password">
    <label>Channel (NVR-এ ক্যামেরার নম্বর)</label>
    <input id="cam_channel" type="number" min="1" value="1">
    <button type="button" onclick="buildRtsp()">🔗 RTSP লিংক বানিয়ে বসান</button>
    <span id="rtsp_msg" class="ok"></span>
    <form method="post" style="margin-top:16px">
      <label>ক্যামেরার নাম (যেমন: প্রধান দরজা)</label>
      <input name="name" required placeholder="প্রধান দরজা">
      <label>ক্যামেরা সোর্স (RTSP লিংক, অথবা ওয়েবক্যাম হলে 0)</label>
      <input name="source" required placeholder="rtsp://admin:password@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0">
      <button>ক্যামেরা যোগ করুন</button></form>
    <script>
    function buildRtsp() {{
      var brand = document.getElementById('cam_brand').value;
      var ip = document.getElementById('cam_ip').value.trim();
      var user = encodeURIComponent(document.getElementById('cam_user').value.trim() || 'admin');
      var pass = encodeURIComponent(document.getElementById('cam_pass').value);
      var ch = document.getElementById('cam_channel').value || '1';
      if (!ip) {{ alert('IP বসান'); return; }}
      var url;
      if (brand === 'dahua') {{
        url = 'rtsp://' + user + ':' + pass + '@' + ip +
              ':554/cam/realmonitor?channel=' + ch + '&subtype=0';
      }} else if (brand === 'hikvision') {{
        url = 'rtsp://' + user + ':' + pass + '@' + ip +
              ':554/Streaming/Channels/' + ch + '01';
      }} else {{
        url = 'rtsp://' + user + ':' + pass + '@' + ip + ':554/stream1';
      }}
      document.getElementsByName('source')[0].value = url;
      document.getElementById('rtsp_msg').textContent =
        'লিংক বসানো হয়েছে — নাম দিয়ে "ক্যামেরা যোগ করুন" চাপুন';
    }}
    </script></div>
    <div class="card"><h3>🎥 সব ক্যামেরা</h3>
    <table><tr><th>নাম ও অবস্থা</th><th>নাম / সোর্স বদলান</th><th></th></tr>
    {rows}</table></div>
    """.format(rows=rows or '<tr><td colspan="3" class="muted">ক্যামেরা নেই</td></tr>')
    return page("ক্যামেরা", body)


@app.route("/cameras/<int:cid>/edit", methods=["POST"])
@login_required
def edit_camera(cid):
    name = request.form.get("name", "").strip()
    source = request.form.get("source", "").strip()
    if name and source:
        conn = get_db()
        conn.execute("UPDATE cameras SET name=?, source=? WHERE id=?",
                     (name, source, cid))
        conn.commit()
        conn.close()
        manager.sync()
        flash("ক্যামেরা আপডেট হয়েছে")
    return redirect(url_for("cameras"))


@app.route("/cameras/<int:cid>/toggle", methods=["POST"])
@login_required
def toggle_camera(cid):
    conn = get_db()
    conn.execute("UPDATE cameras SET enabled = 1 - enabled WHERE id=?", (cid,))
    conn.commit()
    conn.close()
    manager.sync()
    return redirect(url_for("cameras"))


@app.route("/cameras/<int:cid>/delete", methods=["POST"])
@login_required
def delete_camera(cid):
    conn = get_db()
    conn.execute("DELETE FROM cameras WHERE id=?", (cid,))
    conn.commit()
    conn.close()
    manager.sync()
    flash("ক্যামেরা মুছে ফেলা হয়েছে")
    return redirect(url_for("cameras"))


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    if request.method == "POST":
        CONFIG["cooldown_minutes"] = max(
            0, request.form.get("cooldown_minutes", type=float) or 0)
        CONFIG["threshold"] = min(120, max(
            30, request.form.get("threshold", type=float) or 75))
        CONFIG["log_unknown"] = bool(request.form.get("log_unknown"))
        CONFIG["detect_threshold"] = min(0.9, max(
            0.4, request.form.get("detect_threshold", type=float) or 0.65))
        new_pw = request.form.get("new_password", "").strip()
        if new_pw:
            CONFIG["admin_password_hash"] = generate_password_hash(new_pw)
        save_config(CONFIG)
        flash("সেটিংস সেভ হয়েছে")
        return redirect(url_for("settings"))
    online, total = manager.counts()
    body = """
    <div class="card"><h3>⚙️ সেটিংস</h3>
    <p class="muted">ক্যামেরা যোগ/বদল <a href="/cameras" style="color:#38bdf8">
    ক্যামেরা পেজে</a> করুন। এখন {online}/{total} ক্যামেরা চলছে।</p>
    <form method="post">
    <label>একই ব্যক্তির একই ক্যামেরায় দুই এন্ট্রির মাঝে বিরতি (মিনিট)</label>
    <input name="cooldown_minutes" type="number" step="0.5" min="0" value="{cooldown}">
    <label>চেনার কড়াকড়ি (30–120; কম = কড়া, ভুল চেনা কম; বেশি = সহজে চেনে)</label>
    <input name="threshold" type="number" min="30" max="120" value="{threshold}">
    <label>মুখ ধরার সংবেদনশীলতা (0.4–0.9; কম = দূরের ছোট মুখও ধরে, বেশি = ভুল বাক্স কম)</label>
    <input name="detect_threshold" type="number" step="0.05" min="0.4" max="0.9" value="{detect}">
    <label><input type="checkbox" name="log_unknown" style="width:auto" {unknown}>
      অচেনা মুখও এন্ট্রি লগে রাখুন (ছবিসহ)</label>
    <label>নতুন admin password (বদলাতে না চাইলে খালি রাখুন)</label>
    <input name="new_password" type="password">
    <button>সেভ করুন</button></form></div>
    """.format(online=online, total=total,
               cooldown=CONFIG["cooldown_minutes"],
               threshold=CONFIG["threshold"],
               detect=CONFIG.get("detect_threshold", 0.65),
               unknown="checked" if CONFIG["log_unknown"] else "")
    return page("সেটিংস", body)


@app.route("/api/status")
@login_required
def api_status():
    conn = get_db()
    today = date.today().isoformat()
    online, total = manager.counts()
    data = {
        "cameras_online": online,
        "cameras_total": total,
        "persons": conn.execute("SELECT COUNT(*) c FROM persons").fetchone()["c"],
        "today_entries": conn.execute(
            "SELECT COUNT(*) c FROM entries WHERE entry_time LIKE ?",
            (today + "%",)).fetchone()["c"],
    }
    conn.close()
    return jsonify(data)


init_db()
train_recognizer()

if __name__ == "__main__":
    manager.sync()
    if not os.environ.get("FACE_ENTRY_NO_BROWSER"):
        threading.Timer(1.5, lambda: webbrowser.open(
            "http://localhost:5000")).start()
    print("Face Entry চলছে: http://localhost:5000  (admin / admin123)")
    app.run(host="0.0.0.0", port=5000, threaded=True)
