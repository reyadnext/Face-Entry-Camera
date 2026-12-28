#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Face Entry Camera v1.0.2
IP ক্যামেরা / ওয়েবক্যামের সামনে কেউ এলে ফেস চিনে নাম + সময়সহ এন্ট্রি লগ রাখে।

চালানো:  python app.py   (অথবা Windows-এ start.bat ডাবল-ক্লিক)
ব্রাউজার: http://localhost:5000   লগইন: admin / admin123 (Settings থেকে বদলানো যায়)
"""
import csv
import html
import io
import json
import os
import secrets
import sqlite3
import threading
import time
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
    "threshold": 75,               # LBPH দূরত্ব; কম = কড়া মিল, বেশি = সহজে চেনে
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
            distance REAL
        );
        CREATE INDEX IF NOT EXISTS idx_entries_time ON entries(entry_time);
    """)
    conn.commit()
    conn.close()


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


def detect_faces(gray):
    return CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                    minSize=(60, 60))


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


def log_entry(person_id, name, frame, distance):
    now = datetime.now()
    ts = now.strftime("%Y-%m-%d %H:%M:%S")
    fname = "{}_{}_{}.jpg".format(now.strftime("%Y%m%d_%H%M%S"),
                                  person_id if person_id else "unknown",
                                  secrets.token_hex(3))
    cv2.imwrite(os.path.join(SNAP_DIR, fname), frame)
    conn = get_db()
    conn.execute(
        "INSERT INTO entries(person_id, name_snapshot, entry_time, photo_path, distance)"
        " VALUES(?,?,?,?,?)",
        (person_id, name, ts, fname, distance))
    conn.commit()
    conn.close()
    return ts


# ---------------------------------------------------------------- camera
def placeholder_frame(text="Camera not connected"):
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)
    cv2.putText(frame, text, (40, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (200, 200, 200), 2)
    cv2.putText(frame, "Settings page-e camera source check korun", (40, 275),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
    return frame


class Camera:
    """ব্যাকগ্রাউন্ড থ্রেডে ক্যামেরা পড়ে, ফেস চেনে, এন্ট্রি লগ করে।"""

    def __init__(self):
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

    def restart(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self.start()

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
            source = CONFIG["camera_source"]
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
        if w > 960:
            frame = cv2.resize(frame, (960, int(h * 960 / w)))
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = detect_faces(gray)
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
                              frame, distance)
                    self._last_entry[key] = now
        for key in list(self._seen_streak):
            if key not in seen_now:
                del self._seen_streak[key]
        cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
        return frame


camera = Camera()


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
        status = ('<span class="ok">● ক্যামেরা চলছে</span>' if camera.connected
                  else '<span class="bad">● ক্যামেরা বন্ধ</span>')
        nav = ("<nav><b>📷 Face Entry</b>"
               '<a href="/">ড্যাশবোর্ড</a><a href="/live">লাইভ ক্যামেরা</a>'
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
        "<tr><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(r["name_snapshot"]), html.escape(r["entry_time"]),
            ('<img class="thumb" src="/snapshot/{}">'.format(r["photo_path"]))
            if r["photo_path"] else "")
        for r in recent) or '<tr><td colspan="3" class="muted">এখনো কোনো এন্ট্রি নেই</td></tr>'
    body = """
    <div class="grid">
      <div class="card"><div class="stat">{persons}</div>নিবন্ধিত ব্যক্তি</div>
      <div class="card"><div class="stat">{today}</div>আজকের এন্ট্রি</div>
      <div class="card"><div class="stat">{unknown_today}</div>আজ অচেনা মুখ</div>
      <div class="card"><div class="stat">{total}</div>মোট এন্ট্রি (সবসময়)</div>
    </div>
    <div class="card"><h3>সর্বশেষ এন্ট্রি</h3>
    <table><tr><th>নাম</th><th>সময়</th><th>ছবি</th></tr>{rows}</table>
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
    body = """
    <div class="card"><h3>📹 লাইভ ক্যামেরা</h3>
    <img class="live" src="/video_feed">
    <p class="muted">ক্যামেরার সামনে মুখ এলে সবুজ বাক্সে নাম দেখাবে এবং সময়সহ
    এন্ট্রি লগে জমা হবে। অচেনা মুখে লাল বাক্স (Unknown)।</p></div>
    <div class="card"><h3>ক্যামেরা থেকে মুখের ছবি তোলা (নিবন্ধন)</h3>
    <p class="muted">ব্যক্তিকে ক্যামেরার সামনে দাঁড় করিয়ে বোতাম চাপুন — পরপর ১০টি
    ছবি নেওয়া হবে। ভালো চেনার জন্য মাথা সামান্য ডানে-বামে ঘোরাতে বলুন।
    মোট ২০-৩০টি ছবি হলে সবচেয়ে ভালো চেনে।</p>
    <form method="post" action="/capture">
      <label>ব্যক্তি বাছুন</label><select name="person_id">{options}</select>
      <button>📸 ১০টি ছবি তুলুন</button></form></div>
    """.format(options=options or '<option value="">আগে ব্যক্তি যোগ করুন</option>')
    return page("লাইভ ক্যামেরা", body)


@app.route("/video_feed")
@login_required
def video_feed():
    def gen():
        while True:
            with camera.lock:
                jpeg = camera.latest_jpeg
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
    saved = 0
    for _ in range(10):
        with camera.lock:
            frame = None if camera.raw_frame is None else camera.raw_frame.copy()
        if frame is not None:
            gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            faces = detect_faces(gray)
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
        faces = detect_faces(gray)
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
        rows += """<tr><td>{}</td><td>{}</td><td>{}</td>
        <td><form class="inline" method="post" action="/entries/{}/delete">
        <button class="danger">মুছুন</button></form></td></tr>""".format(
            html.escape(r["name_snapshot"]), html.escape(r["entry_time"]),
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
    <table><tr><th>নাম</th><th>এন্ট্রির সময়</th><th>ছবি</th><th></th></tr>{rows}</table>
    </div>""".format(day=html.escape(request.args.get("date", "")),
                     q=html.escape(request.args.get("q", "")),
                     rows=rows or '<tr><td colspan="4" class="muted">কোনো এন্ট্রি নেই</td></tr>')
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
    writer.writerow(["Name", "Entry Time", "Photo"])
    for r in rows:
        writer.writerow([r["name_snapshot"], r["entry_time"], r["photo_path"]])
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


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    if request.method == "POST":
        old_source = CONFIG["camera_source"]
        CONFIG["camera_source"] = request.form.get("camera_source", "0").strip() or "0"
        CONFIG["cooldown_minutes"] = max(
            0, request.form.get("cooldown_minutes", type=float) or 0)
        CONFIG["threshold"] = min(120, max(
            30, request.form.get("threshold", type=float) or 75))
        CONFIG["log_unknown"] = bool(request.form.get("log_unknown"))
        new_pw = request.form.get("new_password", "").strip()
        if new_pw:
            CONFIG["admin_password_hash"] = generate_password_hash(new_pw)
        save_config(CONFIG)
        if CONFIG["camera_source"] != old_source:
            camera.restart()
        flash("সেটিংস সেভ হয়েছে")
        return redirect(url_for("settings"))
    body = """
    <div class="card"><h3>🎥 IP ক্যামেরার RTSP লিংক বানান</h3>
    <p class="muted">ক্যামেরার তথ্য বসিয়ে বোতাম চাপলেই নিচের "ক্যামেরা সোর্স" ঘরে
    লিংক বসে যাবে, তারপর "সেভ করুন" চাপুন। Dahua ক্যামেরার ডিফল্ট IP সাধারণত
    <b>192.168.1.108</b> (বদলানো থাকলে Dahua ConfigTool বা রাউটারের
    connected devices তালিকায় আসল IP দেখা যাবে)।<br>
    <b>NVR থেকে সরাসরি নিতে চাইলে:</b> IP-র জায়গায় <b>NVR-এর IP</b>,
    username/password-এ <b>NVR-এর</b> username/password, আর Channel-এ
    দরজার ক্যামেরাটা NVR-এ কত নম্বর ক্যামেরা সেটা বসান।</p>
    <label>ক্যামেরার ব্র্যান্ড</label>
    <select id="cam_brand">
      <option value="dahua" selected>Dahua</option>
      <option value="hikvision">Hikvision</option>
      <option value="generic">অন্যান্য / সাধারণ</option>
    </select>
    <label>ক্যামেরার IP (NVR থেকে নিলে NVR-এর IP)</label>
    <input id="cam_ip" placeholder="192.168.1.108">
    <label>Username (NVR থেকে নিলে NVR-এর username)</label>
    <input id="cam_user" value="admin">
    <label>Password (NVR থেকে নিলে NVR-এর password)</label>
    <input id="cam_pass" type="password" placeholder="পাসওয়ার্ড">
    <label>Channel (একটি ক্যামেরা হলে 1; NVR হলে কোন ক্যামেরা নম্বর)</label>
    <input id="cam_channel" type="number" min="1" value="1">
    <button type="button" onclick="buildRtsp()">🔗 RTSP লিংক বানিয়ে বসান</button>
    <span id="rtsp_msg" class="ok"></span>
    <script>
    function buildRtsp() {{
      var brand = document.getElementById('cam_brand').value;
      var ip = document.getElementById('cam_ip').value.trim();
      var user = encodeURIComponent(document.getElementById('cam_user').value.trim() || 'admin');
      var pass = encodeURIComponent(document.getElementById('cam_pass').value);
      var ch = document.getElementById('cam_channel').value || '1';
      if (!ip) {{ alert('ক্যামেরার IP বসান'); return; }}
      var url;
      if (brand === 'dahua') {{
        url = 'rtsp://' + user + ':' + pass + '@' + ip +
              ':554/cam/realmonitor?channel=' + ch + '&subtype=1';
      }} else if (brand === 'hikvision') {{
        url = 'rtsp://' + user + ':' + pass + '@' + ip +
              ':554/Streaming/Channels/' + ch + '02';
      }} else {{
        url = 'rtsp://' + user + ':' + pass + '@' + ip + ':554/stream1';
      }}
      document.getElementsByName('camera_source')[0].value = url;
      document.getElementById('rtsp_msg').textContent =
        'লিংক বসানো হয়েছে — এখন নিচে "সেভ করুন" চাপুন';
    }}
    </script></div>
    <div class="card"><h3>⚙️ সেটিংস</h3><form method="post">
    <label>ক্যামেরা সোর্স — ওয়েবক্যাম হলে 0, IP ক্যামেরা হলে RTSP লিংক</label>
    <input name="camera_source" value="{source}"
      placeholder="rtsp://admin:password@192.168.1.10:554/stream1">
    <p class="muted">Hikvision: rtsp://user:pass@IP:554/Streaming/Channels/101<br>
    Dahua: rtsp://user:pass@IP:554/cam/realmonitor?channel=1&amp;subtype=0<br>
    সাধারণ: rtsp://user:pass@IP:554/stream1 — ক্যামেরার ম্যানুয়ালে RTSP ঠিকানা থাকে।
    সাব-স্ট্রিম (subtype=1 / Channels/102) নিলে PC-তে চাপ কম পড়ে।</p>
    <label>একই ব্যক্তির দুই এন্ট্রির মাঝে বিরতি (মিনিট)</label>
    <input name="cooldown_minutes" type="number" step="0.5" min="0" value="{cooldown}">
    <label>চেনার কড়াকড়ি (30–120; কম = কড়া, ভুল চেনা কম; বেশি = সহজে চেনে)</label>
    <input name="threshold" type="number" min="30" max="120" value="{threshold}">
    <label><input type="checkbox" name="log_unknown" style="width:auto" {unknown}>
      অচেনা মুখও এন্ট্রি লগে রাখুন (ছবিসহ)</label>
    <label>নতুন admin password (বদলাতে না চাইলে খালি রাখুন)</label>
    <input name="new_password" type="password">
    <button>সেভ করুন</button></form>
    <p class="muted">ক্যামেরা অবস্থা: {status}{error}</p></div>
    """.format(source=html.escape(str(CONFIG["camera_source"])),
               cooldown=CONFIG["cooldown_minutes"],
               threshold=CONFIG["threshold"],
               unknown="checked" if CONFIG["log_unknown"] else "",
               status="চলছে ✓" if camera.connected else "বন্ধ",
               error=(" — " + html.escape(camera.last_error)) if camera.last_error else "")
    return page("সেটিংস", body)


@app.route("/api/status")
@login_required
def api_status():
    conn = get_db()
    today = date.today().isoformat()
    data = {
        "camera_connected": camera.connected,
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
    camera.start()
    if not os.environ.get("FACE_ENTRY_NO_BROWSER"):
        threading.Timer(1.5, lambda: webbrowser.open(
            "http://localhost:5000")).start()
    print("Face Entry চলছে: http://localhost:5000  (admin / admin123)")
    app.run(host="0.0.0.0", port=5000, threaded=True)
