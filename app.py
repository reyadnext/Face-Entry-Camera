#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Face Entry Camera v3.1.0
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
UNKNOWN_DIR = os.path.join(DATA_DIR, "unknown")
DB_PATH = os.path.join(DATA_DIR, "face_entry.db")
CONFIG_PATH = os.path.join(DATA_DIR, "config.json")
FACE_SIZE = 200

os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(SNAP_DIR, exist_ok=True)
os.makedirs(UNKNOWN_DIR, exist_ok=True)
# RTSP স্ট্রিম TCP দিয়ে নিলে ছবি ভাঙে কম
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

# ---------------------------------------------------------------- config
DEFAULT_CONFIG = {
    "camera_source": "0",          # "0" = ওয়েবক্যাম, অথবা rtsp://user:pass@192.168.1.10:554/...
    "cooldown_minutes": 5,         # একই ব্যক্তির আবার এন্ট্রি হতে এত মিনিট অপেক্ষা
    "threshold": 75,
    "detect_threshold": 0.65,
    "recognize_cosine": 0.50,      # নিবন্ধিত মুখ চেনার মিল (বেশি = কড়া)
    "unknown_match_cosine": 0.42,  # অচেনা প্রোফাইলে মেলানোর মিল
    "unknown_sample_seconds": 20,
    "unknown_entry_cooldown_seconds": 20,  # অচেনা এন্ট্রির মাঝে কমপক্ষে এই বিরতি  # অচেনা ছবি জমানোর বিরতি  # মুখ ধরার সংবেদনশীলতা (0.5-0.9; কম = ছোট মুখও ধরে)               # LBPH দূরত্ব; কম = কড়া মিল, বেশি = সহজে চেনে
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
    if cfg.get("recognize_cosine") == 0.40:  # পুরনো ঢিলা মান
        cfg["recognize_cosine"] = 0.50
        changed = True
    if cfg.get("unknown_entry_cooldown_seconds") == 60:
        cfg["unknown_entry_cooldown_seconds"] = 20
        changed = True
    if cfg.get("unknown_match_cosine") == 0.50:  # পুরনো কড়া মান
        cfg["unknown_match_cosine"] = 0.42
        changed = True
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
        CREATE TABLE IF NOT EXISTS unknown_profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            sample_count INTEGER DEFAULT 0,
            embedding TEXT NOT NULL,
            cover TEXT DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS cameras (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            source TEXT NOT NULL,
            enabled INTEGER DEFAULT 1,
            created_at TEXT NOT NULL
        );
    """)
    # পুরনো ডেটাবেসে নতুন কলাম যোগ (v1.1 মাইগ্রেশন)
    ucols = [r[1] for r in conn.execute("PRAGMA table_info(unknown_profiles)")]
    if ucols and "body_feature" not in ucols:
        conn.execute("ALTER TABLE unknown_profiles"
                     " ADD COLUMN body_feature TEXT DEFAULT ''")
    if ucols and "sample_embeddings" not in ucols:
        conn.execute("ALTER TABLE unknown_profiles"
                     " ADD COLUMN sample_embeddings TEXT DEFAULT '[]'")
    pcols = [r[1] for r in conn.execute("PRAGMA table_info(persons)")]
    if "user_id" not in pcols:
        conn.execute("ALTER TABLE persons ADD COLUMN user_id TEXT DEFAULT ''")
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


def face_quality(f, frame_w, frame_h):
    """YuNet ফলাফল থেকে ছবিটা প্রোফাইলের জন্য যথেষ্ট পরিষ্কার কিনা।
    পাশের আধা-মুখ, মাথার পেছন, কাটা/অতিরিক্ত বড় ছবি বাদ যায়।"""
    x, y, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
    score = float(f[14]) if len(f) > 14 else 0.0
    if score < 0.80 or fw < 50 or fh < 50:
        return 0
    if fw > 0.45 * frame_w or fh > 0.65 * frame_h:
        return 0
    if x < 4 or y < 4 or x + fw > frame_w - 4 or y + fh > frame_h - 4:
        return 0
    if not 0.7 <= fw / max(fh, 1) <= 1.4:
        return 0
    if len(f) < 14:
        return 0
    r_eye, l_eye = (float(f[4]), float(f[5])), (float(f[6]), float(f[7]))
    nose = (float(f[8]), float(f[9]))
    r_mouth, l_mouth = (float(f[10]), float(f[11])), (float(f[12]), float(f[13]))
    eye_dist = abs(l_eye[0] - r_eye[0])
    if not 0.22 <= eye_dist / max(fw, 1) <= 0.65:
        return 0
    if not (max(r_eye[1], l_eye[1]) < nose[1] < min(r_mouth[1], l_mouth[1])):
        return 0
    eye_mid = (r_eye[0] + l_eye[0]) / 2
    if score >= 0.88 and fw >= 70 and 0.35 <= eye_dist / max(fw, 1) <= 0.52 \
            and abs(nose[0] - eye_mid) <= 0.08 * fw:
        return 2  # একদম পরিষ্কার সামনের মুখ — প্রোফাইলের ছবি রাখা যাবে
    return 1


def crop_sharpness(crop):
    """ছবি কতটা ঝকঝকে (blur হলে কম)।"""
    try:
        gray = crop if len(crop.shape) == 2 else cv2.cvtColor(
            crop, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except Exception:
        return 0.0


def detect_faces_detailed(img):
    """[(x, y, w, h, good), ...] — good মানে পরিষ্কার সামনের মুখ।"""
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
                    good = face_quality(f, w, h)
                    x, y = max(0, x), max(0, y)
                    fw, fh = min(fw, w - x), min(fh, h - y)
                    if fw >= 20 and fh >= 20:
                        boxes.append((x, y, fw, fh, good, f))
            return boxes
        except Exception:
            pass
    gray = cv2.equalizeHist(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
    return [(int(x), int(y), int(fw), int(fh), (2 if fw >= 90 else 1 if fw >= 60 else 0), None)
            for (x, y, fw, fh) in CASCADE.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40))]


def detect_faces(img):
    """রঙিন বা গ্রে ছবি থেকে [(x, y, w, h), ...] মুখের বাক্স ফেরত দেয়।"""
    return [box[:4] for box in detect_faces_detailed(img)]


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
                img = cv2.imread(os.path.join(folder, fn), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                images.append(cv2.resize(img, (FACE_SIZE, FACE_SIZE)))
                labels.append(int(pid))
    # SFace embedding (থাকলে চেনা আরও নির্ভরযোগ্য)
    global _person_embeddings
    embeddings = {}
    by_person = {}
    for img, label in zip(images, labels):
        by_person.setdefault(label, []).append(img)
    for pid, imgs in by_person.items():
        feats = [face_embedding(i) for i in imgs[:30]]
        feats = [f for f in feats if f is not None]
        if feats:
            mean = np.mean(feats, axis=0)
            embeddings[pid] = mean / np.linalg.norm(mean)
    _person_embeddings = embeddings
    gray_images = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in images]
    with _recognizer_lock:
        if gray_images:
            rec = cv2.face.LBPHFaceRecognizer_create()
            rec.train(gray_images, np.array(labels))
            _recognizer = rec
            _trained_person_ids = set(labels)
        else:
            _recognizer = None
            _trained_person_ids = set()
    return len(images)


def recognize(face_gray):
    """(person_id বা None, distance) ফেরত দেয়। distance কম = ভালো মিল।"""
    if _person_embeddings:
        embedding = face_embedding(face_gray)
        if embedding is not None:
            scores = sorted(
                ((float(np.dot(embedding, stored)), pid)
                 for pid, stored in _person_embeddings.items()),
                reverse=True)
            best_score, best_id = scores[0]
            second = scores[1][0] if len(scores) > 1 else -1.0
            distance = (1.0 - best_score) * 100
            if best_score >= float(CONFIG.get("recognize_cosine", 0.50)) \
                    and best_score - second >= 0.05:
                return int(best_id), float(distance)
            return None, float(distance)
    with _recognizer_lock:
        rec = _recognizer
    if rec is None:
        return None, None
    gray = face_gray if len(face_gray.shape) == 2 else cv2.cvtColor(
        face_gray, cv2.COLOR_BGR2GRAY)
    face = cv2.GaussianBlur(cv2.resize(gray, (FACE_SIZE, FACE_SIZE)), (3, 3), 0)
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


# ---------------------------------------------------------------- unknown profiles
# অচেনা মুখের ছবি জমিয়ে একই মানুষকে এক প্রোফাইলে গোছানো হয় (SFace embedding
# মিলিয়ে)। পরে নাম দিলে প্রোফাইলটা নিবন্ধিত ব্যক্তি হয়ে যায়।
SFACE_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/"
             "main/models/face_recognition_sface/"
             "face_recognition_sface_2021dec.onnx")
SFACE_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
SFACE_PATH = os.path.join(DATA_DIR, "models", "face_recognition_sface.onnx")
_sface_local = threading.local()
_sface_next_try = [0.0]
_unknown_lock = threading.Lock()
_person_embeddings = {}


def _ensure_sface_model():
    if os.path.exists(SFACE_PATH):
        return True
    if time.time() < _sface_next_try[0]:
        return False
    with _yunet_lock:
        if os.path.exists(SFACE_PATH):
            return True
        try:
            os.makedirs(os.path.dirname(SFACE_PATH), exist_ok=True)
            tmp = SFACE_PATH + ".tmp"
            print("SFace model downloading (38MB, first time only)...")
            urllib.request.urlretrieve(SFACE_URL, tmp)
            digest = hashlib.sha256(open(tmp, "rb").read()).hexdigest()
            if digest != SFACE_SHA256:
                os.remove(tmp)
                raise ValueError("model checksum mismatch")
            os.replace(tmp, SFACE_PATH)
            print("SFace face model downloaded")
            return True
        except Exception as exc:
            print("SFace download failed:", exc)
            _sface_next_try[0] = time.time() + 120
            return False


def _sface_recognizer():
    if not _ensure_sface_model():
        return None
    recognizer = getattr(_sface_local, "recognizer", None)
    if recognizer is None:
        recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
        _sface_local.recognizer = recognizer
    return recognizer


def aligned_face_crop(frame, face_row):
    """ল্যান্ডমার্ক দিয়ে মুখ সোজা করে 112x112 রঙিন crop দেয় (মেলানো সহজ হয়)।"""
    if face_row is None:
        return None
    try:
        recognizer = _sface_recognizer()
        if recognizer is None:
            return None
        return recognizer.alignCrop(frame, face_row)
    except Exception:
        return None


def face_embedding(crop):
    """মুখের crop থেকে 128-মাত্রার embedding (normalized) বা None।"""
    if crop is None:
        return None
    try:
        recognizer = _sface_recognizer()
        if recognizer is None:
            return None
        color = crop if len(crop.shape) == 3 else cv2.cvtColor(
            crop, cv2.COLOR_GRAY2BGR)
        face = cv2.resize(color, (112, 112))
        feature = recognizer.feature(face).flatten().astype(np.float64)
        norm = np.linalg.norm(feature)
        return feature / norm if norm else None
    except Exception:
        return None


def _save_unknown_sample(profile_id, crop_gray):
    folder = os.path.join(UNKNOWN_DIR, str(profile_id))
    os.makedirs(folder, exist_ok=True)
    fname = "{}_{}.jpg".format(int(time.time() * 1000), secrets.token_hex(2))
    img = cv2.resize(crop_gray, (FACE_SIZE, FACE_SIZE))
    cv2.imwrite(os.path.join(folder, fname), img)
    return fname


def body_feature(frame, x, y, fw, fh):
    """মুখের নিচের শরীর/পোশাকের রঙের feature (কালো শার্ট ইত্যাদি)।
    উপরের ও নিচের অংশের HSV histogram — খুব fast, latency বাড়ে না।"""
    try:
        h, w = frame.shape[:2]
        bw = int(fw * 2.4)
        bx1 = max(0, int(x + fw / 2 - bw / 2))
        bx2 = min(w, bx1 + bw)
        by1 = min(h, y + fh)
        by2 = min(h, by1 + int(fh * 3.2))
        if bx2 - bx1 < 20 or by2 - by1 < 30:
            return None
        body = cv2.resize(frame[by1:by2, bx1:bx2], (64, 128))
        hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
        parts = []
        for part in (hsv[:64], hsv[64:]):
            hist = cv2.calcHist([part], [0, 1, 2], None,
                                [12, 4, 4], [0, 180, 0, 256, 0, 256])
            parts.append(hist.flatten())
        feat = np.concatenate(parts).astype(np.float64)
        norm = np.linalg.norm(feat)
        return feat / norm if norm else None
    except Exception:
        return None


def assign_unknown(crop_gray, save_sample=True, allow_new=True, body=None):
    """অচেনা মুখকে আগের প্রোফাইলে মেলায়, না মিললে নতুন প্রোফাইল বানায়।
    profile_id বা None (মডেল না থাকলে) ফেরত দেয়।"""
    embedding = face_embedding(crop_gray)
    if embedding is None:
        return None
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    threshold = float(CONFIG.get("unknown_match_cosine", 0.42))
    with _unknown_lock:
        conn = get_db()
        profiles = conn.execute("SELECT * FROM unknown_profiles").fetchall()
        best_id, best_score = None, -1.0
        for p in profiles:
            try:
                stored = np.array(json.loads(p["embedding"]), dtype=np.float64)
            except Exception:
                continue
            mean_score = float(np.dot(embedding, stored))
            sample_max = mean_score
            try:
                samples = [np.array(s, dtype=np.float64) for s in
                           json.loads(p["sample_embeddings"] or "[]")]
                samples = [s for s in samples if s.shape == embedding.shape]
                if samples:
                    sample_max = float(np.max(np.array(samples) @ embedding))
            except Exception:
                pass
            score = 0.6 * mean_score + 0.4 * sample_max
            if body is not None:
                try:
                    stored_body = np.array(
                        json.loads(p["body_feature"] or "[]"),
                        dtype=np.float64)
                    if stored_body.shape == body.shape:
                        body_score = float(np.dot(body, stored_body))
                        if body_score < 0.35 and score < 0.75:
                            continue  # পোশাক একদম আলাদা + মুখও নিশ্চিত নয়
                        score = 0.7 * score + 0.3 * body_score
                except Exception:
                    pass
            needed = threshold + 0.13 if p["sample_count"] >= 15 else threshold
            if score >= needed and score > best_score:
                best_id, best_score = p["id"], score
        if best_id is not None:
            row = conn.execute("SELECT * FROM unknown_profiles WHERE id=?",
                               (best_id,)).fetchone()
            count = row["sample_count"]
            stored = np.array(json.loads(row["embedding"]), dtype=np.float64)
            merged = stored
            if save_sample and count < 30:
                merged = stored * min(count, 5) + embedding
                merged = merged / np.linalg.norm(merged)
            cover = row["cover"]
            try:
                samples = json.loads(row["sample_embeddings"] or "[]")
            except Exception:
                samples = []
            if save_sample and count < 30:
                vectors = [np.array(s, dtype=np.float64) for s in samples]
                vectors = [v for v in vectors if v.shape == embedding.shape]
                duplicate = bool(vectors) and float(
                    np.max(np.array(vectors) @ embedding)) >= 0.92
                if not duplicate:
                    fname = _save_unknown_sample(best_id, crop_gray)
                    cover = fname  # সবচেয়ে পরিষ্কার ছবিটাই কভার হবে
                    count += 1
                    samples = (samples + [embedding.tolist()])[-30:]
            body_json = row["body_feature"] or ""
            if body is not None and save_sample:
                try:
                    old_body = np.array(json.loads(body_json or "[]"),
                                        dtype=np.float64)
                    if old_body.shape == body.shape:
                        merged_body = old_body * min(count, 5) + body
                        merged_body = merged_body / np.linalg.norm(merged_body)
                        body_json = json.dumps(merged_body.tolist())
                    else:
                        body_json = json.dumps(body.tolist())
                except Exception:
                    body_json = json.dumps(body.tolist())
            conn.execute(
                "UPDATE unknown_profiles SET embedding=?, sample_count=?,"
                " last_seen=?, cover=?, sample_embeddings=?, body_feature=?"
                " WHERE id=?",
                (json.dumps(merged.tolist()), count, now, cover,
                 json.dumps(samples), body_json, best_id))
            conn.commit()
            conn.close()
            return best_id
        if not allow_new or min(crop_gray.shape[:2]) < 40:
            conn.close()
            return None  # পরিষ্কার ছবি না পেলে নতুন প্রোফাইল নয়
        cur = conn.execute(
            "INSERT INTO unknown_profiles(created_at, last_seen, sample_count,"
            " embedding, cover, sample_embeddings, body_feature)"
            " VALUES(?,?,0,?,'',?,?)",
            (now, now, json.dumps(embedding.tolist()),
             json.dumps([embedding.tolist()]),
             json.dumps(body.tolist()) if body is not None else ""))
        profile_id = cur.lastrowid
        fname = _save_unknown_sample(profile_id, crop_gray)
        conn.execute(
            "UPDATE unknown_profiles SET sample_count=1, cover=? WHERE id=?",
            (fname, profile_id))
        conn.commit()
        conn.close()
        return profile_id


def unknown_profile_count():
    try:
        conn = get_db()
        n = conn.execute("SELECT COUNT(*) c FROM unknown_profiles").fetchone()["c"]
        conn.close()
        return n
    except Exception:
        return 0


# ---------------------------------------------------------------- camera
def placeholder_frame(text="Camera not connected"):
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)
    cv2.putText(frame, text, (40, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (200, 200, 200), 2)
    cv2.putText(frame, "Cameras page-e source check korun", (40, 275),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
    return frame


def unknown_entry_allowed(camera_name, gap_seconds):
    """শেষ অচেনা এন্ট্রির পর বিরতি পার হয়েছে কিনা (DB থেকে, সব কপির জন্য)।"""
    conn = get_db()
    row = conn.execute(
        "SELECT MAX(entry_time) t FROM entries"
        " WHERE camera_name=? AND (person_id IS NULL OR"
        " entry_time >= datetime('now','localtime','-10 seconds'))",
        (camera_name,)).fetchone()
    conn.close()
    if not row or not row["t"]:
        return True
    try:
        last = datetime.strptime(row["t"], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return True
    return (datetime.now() - last).total_seconds() >= gap_seconds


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
        self._unknown_cache = {}   # bucket -> (profile_id, সময়)
        self._last_unknown_sample = {}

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
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0")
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
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        with self.lock:
            if ok:
                self.latest_jpeg = buf.tobytes()
            if raw is not None:
                self.raw_frame = raw.copy()

    def _process(self, frame, names):
        h, w = frame.shape[:2]
        if w > 1280:
            frame = cv2.resize(frame, (1280, int(h * 1280 / w)))
        now_ts = time.time()
        if now_ts - getattr(self, "_last_detect", 0) < 0.15 and \
                getattr(self, "_cached_boxes", None) is not None:
            for (x, y, fw, fh, color, label) in self._cached_boxes:
                cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)
                cv2.putText(frame, label, (x, max(20, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)
            return frame
        self._last_detect = now_ts
        self._cached_boxes = []
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = detect_faces_detailed(frame)
        seen_now = set()
        cooldown = float(CONFIG["cooldown_minutes"]) * 60
        sample_gap = float(CONFIG.get("unknown_sample_seconds", 20))
        now = time.time()
        for (x, y, fw, fh, good, face_row) in faces:
            crop = aligned_face_crop(frame, face_row)
            if crop is None:
                pad_x, pad_y = int(fw * 0.2), int(fh * 0.2)
                cx1, cy1 = max(0, x - pad_x), max(0, y - pad_y)
                cx2 = min(frame.shape[1], x + fw + pad_x)
                cy2 = min(frame.shape[0], y + fh + pad_y)
                crop = frame[cy1:cy2, cx1:cx2]
            pid, distance = recognize(crop) if good else (None, None)
            profile_id = None
            if pid is not None and pid in names:
                key, name, color = pid, names[pid], (0, 200, 0)
            else:
                pid, color = None, (0, 0, 255)
                # অবস্থান অনুযায়ী bucket: একই জায়গার অচেনা মুখ একই ধরা হয়
                bucket = "u@{},{}".format(x // 80, y // 80)
                key = bucket
                seen_now.add(bucket)
                self._seen_streak[bucket] = self._seen_streak.get(bucket, 0) + 1
                cached = self._unknown_cache.get(bucket)
                if not good:
                    profile_id = None  # খারাপ ছবি দিয়ে প্রোফাইল/এন্ট্রি নয়
                elif cached and now - cached[1] < 2:
                    profile_id = cached[0]
                elif self._seen_streak.get(bucket, 0) >= 2:
                    clear = good >= 2 and crop_sharpness(crop) >= 50
                    save = (now - self._last_unknown_sample.get(bucket, 0) >= sample_gap
                            and clear)
                    profile_id = assign_unknown(
                        crop, save_sample=save, allow_new=clear,
                        body=body_feature(frame, x, y, fw, fh))
                    if save and profile_id:
                        self._last_unknown_sample[bucket] = now
                    self._unknown_cache[bucket] = (profile_id, now)
                name = ("অচেনা #{}".format(profile_id) if profile_id
                        else "অচেনা (Unknown)")
                if profile_id:
                    key = "unknown:{}".format(profile_id)
            seen_now.add(key)
            if not (pid is None and key.startswith("u@")):
                self._seen_streak[key] = self._seen_streak.get(key, 0) + 1
            if not good and pid is None:
                continue  # অস্পষ্ট/মাথার পেছনে বাক্স নয়
            cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)
            self._cached_boxes.append((x, y, fw, fh, color, ""))
            if pid is not None:
                label = name if all(ord(c) < 128 for c in name) else "ID {}".format(key)
            else:
                label = "Unknown #{}".format(profile_id) if profile_id else "Unknown"
            if distance is not None:
                label += " ({:.0f})".format(distance)
            cv2.putText(frame, label, (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            self._cached_boxes[-1] = (x, y, fw, fh, color, label)
            # পরপর ৩ ফ্রেমে দেখা + cooldown পার হলেই এন্ট্রি
            if (pid is not None or profile_id or good) and \
                    self._seen_streak[key] >= 2 and \
                    now - self._last_entry.get(key, 0) >= cooldown:
                unknown_gap = float(CONFIG.get(
                    "unknown_entry_cooldown_seconds", 20))
                if pid is None and not unknown_entry_allowed(
                        self.name, unknown_gap):
                    pass  # অচেনা এন্ট্রির ভিড় ঠেকাতে বিরতি
                elif pid is not None or CONFIG["log_unknown"]:
                    log_entry(pid, name, frame, distance,
                              self.cam_id, self.name)
                    self._last_entry[key] = now
                    if pid is None:
                        self._last_unknown_entry = now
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
        nav = ("<nav><b>📷 Face Entry v3.1.0</b>"
               '<a href="/">ড্যাশবোর্ড</a><a href="/live">লাইভ ক্যামেরা</a>'
               '<a href="/cameras">ক্যামেরা</a>'
               '<a href="/persons">ব্যক্তি যোগ</a>'
               '<a href="/unknown">অচেনা প্রোফাইল ({})</a>'
               '<a href="/entries">এন্ট্রি লগ</a>'
               '<a href="/settings">সেটিংস</a>'
               '<span style="margin-left:auto">{}</span>'
               '<a href="/logout">লগআউট</a></nav>').format(unknown_profile_count(), status)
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
        "unknown_profiles": unknown_profile_count(),
        "unknown_today": conn.execute(
            "SELECT COUNT(*) c FROM entries WHERE entry_time LIKE ? AND person_id IS NULL",
            (today + "%",)).fetchone()["c"],
    }
    recent = conn.execute(
        "SELECT entries.*, persons.user_id AS user_id FROM entries"
        " LEFT JOIN persons ON persons.id = entries.person_id"
        " ORDER BY entries.id DESC LIMIT 10").fetchall()
    conn.close()
    rows = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(r["name_snapshot"] +
                        (" (ID: {})".format(r["user_id"]) if r["user_id"] else "")),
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
      <div class="card"><div class="stat">{unknown_profiles}</div>
        <a href="/unknown" style="color:#e2e8f0">অচেনা প্রোফাইল (নাম দেওয়া বাকি)</a></div>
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


def save_face_sample(person_id, crop):
    crop = cv2.resize(crop, (FACE_SIZE, FACE_SIZE))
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
            faces = [f for f in detect_faces_detailed(frame) if f[4] >= 1]
            if faces:
                x, y, fw, fh, good, row = max(faces, key=lambda f: f[2] * f[3])
                crop = aligned_face_crop(frame, row)
                if crop is None:
                    crop = frame[y:y + fh, x:x + fw]
                save_face_sample(pid, crop)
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
            conn.execute(
                "INSERT INTO persons(name, note, user_id, created_at)"
                " VALUES(?,?,?,?)",
                (name, request.form.get("note", "").strip(),
                 request.form.get("user_id", "").strip(),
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
        pdir = os.path.join(FACES_DIR, str(p["id"]))
        pfiles = sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []
        photos = "".join(
            '<label style="display:inline-block;text-align:center;margin:2px">'
            '<img class="thumb" style="width:72px;display:block" '
            'src="/person-photo/{0}/{1}">'
            '<input type="checkbox" name="selected" value="{1}" '
            'style="width:auto;margin:4px 0 0"></label>'.format(p["id"], f)
            for f in pfiles)
        photo_block = (
            '<details style="margin-top:8px"><summary style="cursor:pointer">'
            '🖼️ ছবি দেখুন / ভুল ছবি বাদ দিন</summary>'
            '<form method="post" action="/persons/{}/delete-samples">'
            '<div>{}</div>'
            '<button class="danger" style="margin-top:6px" '
            "onclick=\"return confirm('টিক দেওয়া ছবিগুলো বাদ দেবেন?')\">"
            '🗑️ টিক দেওয়া ভুল ছবি বাদ দিন</button></form></details>'
            .format(p["id"], photos)) if pfiles else ""
        badge = ('<span class="ok">{}টি ছবি ✓</span>'.format(cnt) if cnt >= 10
                 else '<span class="bad">{}টি ছবি (কমপক্ষে ১০টি দরকার)</span>'.format(cnt))
        rows += """<tr><td><b>{name}</b> <span class="muted">ID: {uid}</span><br>
        <span class="muted">{note}</span>
        <form class="inline" method="post" action="/persons/{pid}/userid"
              style="display:flex;gap:6px;margin-top:6px">
          <input name="user_id" value="{uid}" placeholder="ID বসান"
                 style="margin:0;width:110px"><button>ID সেভ</button></form>
        {photo_block}</td>
        <td>{badge}</td>
        <td><form class="inline" method="post" action="/persons/{pid}/upload"
              enctype="multipart/form-data">
            <input type="file" name="photos" multiple accept="image/*"
                   style="width:auto"><button>ছবি আপলোড</button></form></td>
        <td><form class="inline" method="post" action="/persons/{pid}/delete"
              onsubmit="return confirm('মুছে ফেলবেন? এন্ট্রি লগ থেকে যাবে।')">
            <button class="danger">মুছুন</button></form></td></tr>""".format(
            name=html.escape(p["name"]), note=html.escape(p["note"] or ""),
            uid=html.escape(p["user_id"] or "-", quote=True),
            photo_block=photo_block,
            badge=badge, pid=p["id"])
    body = """
    <div class="card"><h3>➕ নতুন ব্যক্তি যোগ করুন</h3>
    <form method="post"><label>নাম</label><input name="name" required
      placeholder="যেমন: মোঃ রিয়াদ">
    <label>ID (এন্ট্রিতে দেখাবে)</label><input name="user_id" placeholder="যেমন: EMP-101">
    <label>নোট (পদবি/বিভাগ)</label><input name="note" placeholder="ঐচ্ছিক">
    <button>যোগ করুন</button></form></div>
    <div class="card"><h3>নিবন্ধিত ব্যক্তি</h3>
    <table><tr><th>নাম</th><th>মুখের ছবি</th><th>ছবি আপলোড</th><th></th></tr>
    {rows}</table>
    <p class="muted">ছবি আপলোডের ক্ষেত্রে প্রতি ছবিতে একটি করে স্পষ্ট মুখ থাকতে হবে।
    অথবা <a href="/live" style="color:#38bdf8">লাইভ ক্যামেরা</a> থেকে সরাসরি ছবি তুলুন (সবচেয়ে ভালো)।</p></div>
    """.format(rows=rows or '<tr><td colspan="4" class="muted">কেউ নেই</td></tr>')
    return page("ব্যক্তি", body)


@app.route("/persons/<int:pid>/userid", methods=["POST"])
@login_required
def set_user_id(pid):
    conn = get_db()
    conn.execute("UPDATE persons SET user_id=? WHERE id=?",
                 (request.form.get("user_id", "").strip(), pid))
    conn.commit()
    conn.close()
    flash("ID সেভ হয়েছে")
    return redirect(url_for("persons"))


@app.route("/person-photo/<int:pid>/<path:filename>")
@login_required
def person_photo(pid, filename):
    return send_from_directory(os.path.join(FACES_DIR, str(pid)),
                               os.path.basename(filename))


@app.route("/persons/<int:pid>/delete-samples", methods=["POST"])
@login_required
def delete_samples(pid):
    selected = [os.path.basename(f) for f in request.form.getlist("selected")]
    if not selected:
        flash("আগে ভুল ছবিগুলোতে টিক দিন")
        return redirect(url_for("persons"))
    folder = os.path.join(FACES_DIR, str(pid))
    removed = 0
    for fn in selected:
        path = os.path.join(folder, fn)
        if os.path.exists(path):
            os.remove(path)
            removed += 1
    train_recognizer()
    flash("{}টি ভুল ছবি বাদ দেওয়া হয়েছে".format(removed))
    return redirect(url_for("persons"))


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
        faces = [f for f in detect_faces_detailed(img) if f[4] >= 1]
        if not faces:
            failed += 1
            continue
        x, y, fw, fh, good, row = max(faces, key=lambda f: f[2] * f[3])
        crop = aligned_face_crop(img, row)
        if crop is None:
            crop = img[y:y + fh, x:x + fw]
        save_face_sample(pid, crop)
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
    sql = ("SELECT entries.*, persons.user_id AS user_id FROM entries"
           " LEFT JOIN persons ON persons.id = entries.person_id")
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
            html.escape(r["name_snapshot"] +
                        (" (ID: {})".format(r["user_id"]) if r["user_id"] else "")),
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
    writer.writerow(["Name", "ID", "Camera", "Entry Time", "Photo"])
    for r in rows:
        writer.writerow([r["name_snapshot"], r["user_id"] or "", r["camera_name"] or "", r["entry_time"], r["photo_path"]])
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


def recompute_unknown(uid):
    """প্রোফাইলের বাকি ছবি থেকে embedding/count/cover আবার হিসাব করে।
    ছবি না থাকলে প্রোফাইল মুছে False ফেরত দেয়।"""
    folder = os.path.join(UNKNOWN_DIR, str(uid))
    files = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    if len(files) > 60:
        for fn in files[:-60]:
            os.remove(os.path.join(folder, fn))
        files = files[-60:]
    conn = get_db()
    if not files:
        conn.execute("DELETE FROM unknown_profiles WHERE id=?", (uid,))
        conn.commit()
        conn.close()
        if os.path.isdir(folder):
            os.rmdir(folder)
        return False
    feats = []
    for fn in files:
        img = cv2.imread(os.path.join(folder, fn), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            feat = face_embedding(img)
            if feat is not None:
                feats.append(feat)
    if feats:
        mean = np.mean(feats, axis=0)
        embedding = json.dumps((mean / np.linalg.norm(mean)).tolist())
        conn.execute(
            "UPDATE unknown_profiles SET embedding=?, sample_count=?, cover=?,"
            " sample_embeddings=? WHERE id=?",
            (embedding, len(files), files[0],
             json.dumps([feats[i].tolist() for i in
                         np.linspace(0, len(feats) - 1,
                                     min(30, len(feats))).astype(int)]), uid))
    else:
        conn.execute(
            "UPDATE unknown_profiles SET sample_count=?, cover=? WHERE id=?",
            (len(files), files[0], uid))
    conn.commit()
    conn.close()
    return True


def backfill_unknown_embeddings():
    """পুরনো প্রোফাইলের ছবি থেকে sample embedding তৈরি করে (একবার)।"""
    conn = get_db()
    rows = conn.execute("SELECT id, sample_embeddings FROM unknown_profiles").fetchall()
    conn.close()
    for row in rows:
        try:
            samples = json.loads(row["sample_embeddings"] or "[]")
        except Exception:
            samples = []
        folder = os.path.join(UNKNOWN_DIR, str(row["id"]))
        if not samples and os.path.isdir(folder) and os.listdir(folder):
            print("অচেনা প্রোফাইল #{}-এর ছবি মেলানোর জন্য তৈরি হচ্ছে...".format(
                row["id"]), flush=True)
            recompute_unknown(row["id"])


def _profile_vectors(row):
    vectors = []
    try:
        vectors.append(np.array(json.loads(row["embedding"]), dtype=np.float64))
    except Exception:
        pass
    try:
        for sample in json.loads(row["sample_embeddings"] or "[]"):
            vectors.append(np.array(sample, dtype=np.float64))
    except Exception:
        pass
    return [v for v in vectors if v.size]


def auto_merge_unknowns():
    """একই ব্যক্তির আলাদা অচেনা প্রোফাইলগুলো এক করে দেয়।
    কয়টা প্রোফাইল মিলিয়ে দেওয়া হলো তা ফেরত দেয়।"""
    threshold = max(float(CONFIG.get("unknown_match_cosine", 0.42)), 0.55)
    merged_total = 0
    with _unknown_lock:
        while True:
            conn = get_db()
            profiles = conn.execute(
                "SELECT * FROM unknown_profiles ORDER BY sample_count DESC"
            ).fetchall()
            conn.close()
            matrices = {}
            means = {}
            for p in profiles:
                vectors = [v for v in _profile_vectors(p) if v.shape == (128,)]
                matrices[p["id"]] = (np.array(vectors) if vectors
                                     else np.zeros((0, 128)))
                try:
                    means[p["id"]] = np.array(json.loads(p["embedding"]),
                                              dtype=np.float64)
                except Exception:
                    means[p["id"]] = None
            pair = None
            for i in range(len(profiles)):
                for j in range(i + 1, len(profiles)):
                    a = matrices[profiles[i]["id"]]
                    b = matrices[profiles[j]["id"]]
                    ma, mb = means[profiles[i]["id"]], means[profiles[j]["id"]]
                    if not (a.size and b.size and ma is not None
                            and mb is not None and ma.shape == mb.shape):
                        continue
                    best_pair = float(np.max(a @ b.T))
                    score = 0.6 * float(np.dot(ma, mb)) + 0.4 * best_pair
                    if score >= threshold and \
                            profiles[i]["sample_count"] < 30:
                        pair = (profiles[i], profiles[j])  # বড়টাতে ছোটটা যাবে
                        break
                if pair:
                    break
            if not pair:
                return merged_total
            keep, drop = pair
            src_folder = os.path.join(UNKNOWN_DIR, str(drop["id"]))
            dst_folder = os.path.join(UNKNOWN_DIR, str(keep["id"]))
            os.makedirs(dst_folder, exist_ok=True)
            if os.path.isdir(src_folder):
                for fn in sorted(os.listdir(src_folder)):
                    dst = os.path.join(dst_folder, fn)
                    if os.path.exists(dst):
                        dst = os.path.join(
                            dst_folder, "{}_{}".format(drop["id"], fn))
                    os.replace(os.path.join(src_folder, fn), dst)
            conn = get_db()
            conn.execute(
                "UPDATE entries SET name_snapshot=? WHERE name_snapshot=?",
                ("অচেনা #{}".format(keep["id"]),
                 "অচেনা #{}".format(drop["id"])))
            conn.execute(
                "UPDATE unknown_profiles SET last_seen=MAX(last_seen, ?)"
                " WHERE id=?", (drop["last_seen"], keep["id"]))
            conn.commit()
            conn.close()
            recompute_unknown(drop["id"])  # ছবি নেই -> প্রোফাইল মুছে যাবে
            recompute_unknown(keep["id"])
            merged_total += 1


@app.route("/unknown/delete-all", methods=["POST"])
@login_required
def delete_all_unknown():
    conn = get_db()
    count = conn.execute("SELECT COUNT(*) c FROM unknown_profiles").fetchone()["c"]
    conn.execute("DELETE FROM unknown_profiles")
    conn.commit()
    conn.close()
    if os.path.isdir(UNKNOWN_DIR):
        for name in os.listdir(UNKNOWN_DIR):
            folder = os.path.join(UNKNOWN_DIR, name)
            if os.path.isdir(folder):
                for fn in os.listdir(folder):
                    os.remove(os.path.join(folder, fn))
                os.rmdir(folder)
    flash("সব {}টি অচেনা প্রোফাইল মোছা হয়েছে".format(count))
    return redirect(url_for("unknown_profiles"))


@app.route("/unknown/auto-merge", methods=["POST"])
@login_required
def unknown_auto_merge():
    backfill_unknown_embeddings()
    merged = auto_merge_unknowns()
    if merged:
        flash("একই ব্যক্তির {}টি প্রোফাইল মিলিয়ে এক করা হয়েছে".format(merged))
    else:
        flash("মেলানোর মতো একই ব্যক্তির আলাদা প্রোফাইল পাওয়া যায়নি")
    return redirect(url_for("unknown_profiles"))


DUPLICATE_COSINE = 0.92  # এর বেশি মিল = একই ছবি ধরা হয়
_cleanup_status = {"running": False, "message": ""}


def dedupe_unknown_photos(uid):
    """একই ছবি বারবার থাকলে একটা রেখে বাকিগুলো মুছে দেয়।"""
    folder = os.path.join(UNKNOWN_DIR, str(uid))
    files = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    kept_vectors = []
    removed = 0
    for fn in files:
        img = cv2.imread(os.path.join(folder, fn), cv2.IMREAD_GRAYSCALE)
        feat = face_embedding(img) if img is not None else None
        if feat is None:
            continue
        if kept_vectors and float(np.max(np.array(kept_vectors) @ feat)) \
                >= DUPLICATE_COSINE:
            os.remove(os.path.join(folder, fn))
            removed += 1
        else:
            kept_vectors.append(feat)
    if removed:
        recompute_unknown(uid)
    return removed


def recluster_profile(uid):
    """মিক্স ছবি মানুষ অনুযায়ী ভাগ করে; নতুন প্রোফাইলের সংখ্যা ফেরত দেয়।"""
    folder = os.path.join(UNKNOWN_DIR, str(uid))
    files = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    if len(files) < 2:
        return 0
    threshold = float(CONFIG.get("unknown_match_cosine", 0.42))
    clusters = []
    for fn in files:
        img = cv2.imread(os.path.join(folder, fn), cv2.IMREAD_GRAYSCALE)
        feat = face_embedding(img) if img is not None else None
        if feat is None:
            continue
        best, best_score = None, -1.0
        for cluster in clusters:
            score = float(np.dot(feat, cluster[0]))
            anchor = float(np.dot(feat, cluster[2]))
            if anchor < threshold - 0.05:
                continue
            if score > best_score:
                best, best_score = cluster, score
        if best is not None and best_score >= threshold:
            best[1].append(fn)
            merged = best[0] * min(len(best[1]), 5) + feat
            best[0] = merged / np.linalg.norm(merged)
        else:
            clusters.append([feat, [fn], feat])
    clusters = [c for c in clusters if len(c[1]) >= 2]
    if len(clusters) < 2:
        return 0
    clusters.sort(key=lambda c: len(c[1]), reverse=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    created = 0
    for _mean, members, _anchor in clusters[1:]:
        conn = get_db()
        cur = conn.execute(
            "INSERT INTO unknown_profiles(created_at, last_seen, sample_count,"
            " embedding, cover, sample_embeddings) VALUES(?,?,0,'[]','','[]')",
            (now, now))
        new_id = cur.lastrowid
        conn.commit()
        conn.close()
        dst_folder = os.path.join(UNKNOWN_DIR, str(new_id))
        os.makedirs(dst_folder, exist_ok=True)
        for fn in members:
            src = os.path.join(folder, fn)
            if os.path.exists(src):
                os.replace(src, os.path.join(dst_folder, fn))
        recompute_unknown(new_id)
        created += 1
    recompute_unknown(uid)
    return created


def cleanup_unknown_profiles():
    """ছবি match করে সঠিক প্রোফাইল বানায়: ডুপ্লিকেট মোছা, মিক্স ভাগ,
    একই ব্যক্তির প্রোফাইল এক করা।"""
    backfill_unknown_embeddings()
    conn = get_db()
    ids = [r["id"] for r in conn.execute(
        "SELECT id FROM unknown_profiles").fetchall()]
    conn.close()
    created = sum(recluster_profile(uid) for uid in ids)
    merged = auto_merge_unknowns()
    conn = get_db()
    ids = [r["id"] for r in conn.execute(
        "SELECT id FROM unknown_profiles").fetchall()]
    conn.close()
    removed = sum(dedupe_unknown_photos(uid) for uid in ids)
    return {"duplicates_removed": removed, "profiles_created": created,
            "profiles_merged": merged, "profiles_left": len(ids)}


def run_cleanup_in_background():
    if _cleanup_status["running"]:
        return False
    _cleanup_status["running"] = True
    _cleanup_status["message"] = "ছবি match করে সঠিক প্রোফাইল বানানো হচ্ছে..."

    def work():
        try:
            stats = cleanup_unknown_profiles()
            _cleanup_status["message"] = (
                "পরিষ্কার শেষ ({}): {}টি ডুপ্লিকেট ছবি মোছা, {}টি নতুন প্রোফাইল, "
                "{}টি প্রোফাইল এক করা; তখন মোট {}টি অচেনা প্রোফাইল ছিল।".format(
                    datetime.now().strftime("%H:%M"),
                    stats["duplicates_removed"], stats["profiles_created"],
                    stats["profiles_merged"], stats["profiles_left"]))
            print(_cleanup_status["message"], flush=True)
        except Exception as exc:
            _cleanup_status["message"] = "পরিষ্কার করা যায়নি: {}".format(exc)
            print(_cleanup_status["message"], flush=True)
        finally:
            _cleanup_status["running"] = False

    threading.Thread(target=work, daemon=True).start()
    return True


@app.route("/unknown/cleanup", methods=["POST"])
@login_required
def unknown_cleanup():
    if run_cleanup_in_background():
        flash("ছবি match করে সঠিক প্রোফাইল বানানো শুরু হয়েছে — "
              "কিছুক্ষণ পর পেজটা আবার খুলুন")
    else:
        flash("পরিষ্কারের কাজ ইতিমধ্যে চলছে, একটু অপেক্ষা করুন")
    return redirect(url_for("unknown_profiles"))


@app.route("/unknown")
@login_required
def unknown_profiles():
    conn = get_db()
    profiles = conn.execute(
        "SELECT * FROM unknown_profiles ORDER BY last_seen DESC").fetchall()
    people = conn.execute("SELECT * FROM persons ORDER BY name").fetchall()
    conn.close()
    cards = ""
    for p in profiles:
        folder = os.path.join(UNKNOWN_DIR, str(p["id"]))
        files = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
        thumbs = "".join(
            '<label style="display:inline-block;text-align:center;margin:2px">'
            '<img class="thumb" style="width:72px;display:block" '
            'src="/unknown-photo/{0}/{1}">'
            '<input type="checkbox" name="selected" value="{1}" '
            'style="width:auto;margin:4px 0 0"></label>'.format(p["id"], f)
            for f in files)
        merge_options = "".join(
            '<option value="u:{}">অচেনা #{}</option>'.format(o["id"], o["id"])
            for o in profiles if o["id"] != p["id"])
        merge_options += "".join(
            '<option value="p:{}">{} (ID: {})</option>'.format(
                person["id"], html.escape(person["name"]),
                html.escape(person["user_id"] or "-"))
            for person in people)
        cards += """<div class="card">
        <h3 style="margin:4px 0">👤 অচেনা #{pid}
          <span class="muted" style="font-size:14px">— {count}টি ছবি ·
          প্রথম: {created} · শেষ: {last}</span></h3>
        <form method="post" action="/unknown/{pid}/name">
          <div>{thumbs}</div>
          <p class="muted" style="margin:6px 0">ছবি মিক্স হয়ে গেলে অন্য মানুষের
          ছবিগুলোতে টিক দিয়ে "আলাদা প্রোফাইল করুন" চাপুন। নাম দেওয়ার সময়
          টিক দেওয়া ছবিগুলোই ব্যবহার হবে (টিক না দিলে সব ছবি)।</p>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
            <input name="name" placeholder="নাম লিখুন" style="margin:0;flex:2;min-width:160px">
            <input name="user_id" placeholder="ID (যেমন: EMP-101)" style="margin:0;flex:1;min-width:120px">
            <button>✅ নাম দিয়ে প্রোফাইল বানান</button>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px">
            <button formaction="/unknown/{pid}/split">✂️ টিক দেওয়া ছবি আলাদা প্রোফাইল করুন</button>
            <button class="danger" formaction="/unknown/{pid}/delete-selected"
              onclick="return confirm('টিক দেওয়া ছবিগুলো মুছে ফেলবেন?')">
              🗑️ টিক দেওয়া ছবি মুছুন</button>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px">
            <select name="merge_target" style="margin:0;flex:1;min-width:180px">
              {merge_options}</select>
            <button formaction="/unknown/{pid}/merge">
              ➕ টিক দেওয়া ছবি (টিক না দিলে সব) আগের প্রোফাইলে যোগ করুন</button>
          </div>
        </form>
        <form method="post" action="/unknown/{pid}/recluster"
              style="margin-top:8px;display:inline-block">
          <button>🔀 মিক্স ছবি মানুষ অনুযায়ী আবার ভাগ করুন</button></form>
        <form method="post" action="/unknown/{pid}/delete"
              onsubmit="return confirm('এই অচেনা প্রোফাইল ও সব ছবি মুছে ফেলবেন?')"
              style="margin-top:8px">
          <button class="danger">পুরো প্রোফাইল মুছুন</button></form>
        </div>""".format(
            pid=p["id"], count=p["sample_count"],
            created=html.escape(p["created_at"]),
            last=html.escape(p["last_seen"]), thumbs=thumbs,
            merge_options=merge_options or
            '<option value="">যোগ করার মতো প্রোফাইল নেই</option>')
    body = """
    <div class="card"><h3>👤 অচেনা প্রোফাইল</h3>
    <p class="muted">ক্যামেরায় অচেনা মুখ এলেই সফটওয়্যার নিজে নিজে ছবি জমিয়ে
    একই মানুষের ছবিগুলো একটা প্রোফাইলে গুছিয়ে রাখে। ছবি দেখে চিনতে পারলে
    নাম ও ID দিয়ে দিন — তারপর থেকে ওই মানুষ এলে ওই নাম/ID-তেই এন্ট্রি হবে।</p>
    {cleanup_status}
    <div style="display:flex;gap:8px;flex-wrap:wrap">
    <form method="post" action="/unknown/cleanup">
      <button>✨ ছবি match করে সঠিক প্রোফাইল বানান (ডুপ্লিকেট ছবি মুছুন)</button></form>
    <form method="post" action="/unknown/auto-merge">
      <button>🔀 একই ব্যক্তির প্রোফাইলগুলো এক করে দিন</button></form>
    <form method="post" action="/unknown/delete-all"
          onsubmit="return confirm('সব অচেনা প্রোফাইল ও তাদের সব ছবি মুছে ফেলবেন? এন্ট্রি লগ থেকে যাবে।')">
      <button class="danger">🗑️ সব অচেনা প্রোফাইল একসাথে মুছুন</button></form>
    </div></div>
    {cards}
    """.format(
        cleanup_status=('<p class="ok">{}</p>'.format(
            html.escape(_cleanup_status["message"]))
            if _cleanup_status["message"] else ""),
        cards=cards or
               '<div class="card"><p class="muted">এখনো কোনো অচেনা প্রোফাইল নেই। '
               'ক্যামেরায় নতুন মুখ এলে এখানে নিজে নিজে তৈরি হবে।</p></div>')
    return page("অচেনা প্রোফাইল", body)


@app.route("/unknown/<int:uid>/split", methods=["POST"])
@login_required
def split_unknown(uid):
    selected = [os.path.basename(f) for f in request.form.getlist("selected")]
    if not selected:
        flash("আগে ছবিতে টিক দিন")
        return redirect(url_for("unknown_profiles"))
    src_folder = os.path.join(UNKNOWN_DIR, str(uid))
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO unknown_profiles(created_at, last_seen, sample_count,"
        " embedding, cover) VALUES(?,?,0,'[]','')", (now, now))
    new_id = cur.lastrowid
    conn.commit()
    conn.close()
    dst_folder = os.path.join(UNKNOWN_DIR, str(new_id))
    os.makedirs(dst_folder, exist_ok=True)
    moved = 0
    for fn in selected:
        src = os.path.join(src_folder, fn)
        if os.path.exists(src):
            os.replace(src, os.path.join(dst_folder, fn))
            moved += 1
    recompute_unknown(new_id)
    recompute_unknown(uid)
    flash("{}টি ছবি আলাদা করে অচেনা #{} প্রোফাইল বানানো হয়েছে".format(moved, new_id))
    return redirect(url_for("unknown_profiles"))


@app.route("/unknown/<int:uid>/delete-selected", methods=["POST"])
@login_required
def delete_selected_unknown(uid):
    selected = [os.path.basename(f) for f in request.form.getlist("selected")]
    if not selected:
        flash("আগে ছবিতে টিক দিন")
        return redirect(url_for("unknown_profiles"))
    folder = os.path.join(UNKNOWN_DIR, str(uid))
    removed = 0
    for fn in selected:
        path = os.path.join(folder, fn)
        if os.path.exists(path):
            os.remove(path)
            removed += 1
    recompute_unknown(uid)
    flash("{}টি ছবি মোছা হয়েছে".format(removed))
    return redirect(url_for("unknown_profiles"))


@app.route("/unknown/<int:uid>/name", methods=["POST"])
@login_required
def name_unknown(uid):
    name = request.form.get("name", "").strip()
    user_id = request.form.get("user_id", "").strip()
    selected = [os.path.basename(f) for f in request.form.getlist("selected")]
    if not name:
        flash("নাম লিখুন")
        return redirect(url_for("unknown_profiles"))
    conn = get_db()
    profile = conn.execute("SELECT * FROM unknown_profiles WHERE id=?",
                           (uid,)).fetchone()
    if profile is None:
        conn.close()
        flash("প্রোফাইল পাওয়া যায়নি")
        return redirect(url_for("unknown_profiles"))
    src_folder = os.path.join(UNKNOWN_DIR, str(uid))
    all_files = sorted(os.listdir(src_folder)) if os.path.isdir(src_folder) else []
    use_files = [f for f in selected if f in all_files] or all_files
    cur = conn.execute(
        "INSERT INTO persons(name, note, user_id, created_at) VALUES(?,?,?,?)",
        (name, "অচেনা প্রোফাইল #{} থেকে".format(uid), user_id,
         datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    pid = cur.lastrowid
    if len(use_files) == len(all_files):
        # সব ছবি ব্যবহার হলে আগের অচেনা এন্ট্রিগুলোও এই নামে বদলে যাবে
        conn.execute(
            "UPDATE entries SET person_id=?, name_snapshot=?"
            " WHERE name_snapshot=?", (pid, name, "অচেনা #{}".format(uid)))
        conn.execute("DELETE FROM unknown_profiles WHERE id=?", (uid,))
    conn.commit()
    conn.close()
    dst_folder = os.path.join(FACES_DIR, str(pid))
    os.makedirs(dst_folder, exist_ok=True)
    for fn in use_files:
        os.replace(os.path.join(src_folder, fn), os.path.join(dst_folder, fn))
    if len(use_files) == len(all_files):
        if os.path.isdir(src_folder):
            os.rmdir(src_folder)
    else:
        recompute_unknown(uid)
    train_recognizer()
    flash("'{}'{} প্রোফাইল তৈরি হয়েছে ({}টি ছবি দিয়ে)। এখন থেকে এই নামেই "
          "এন্ট্রি হবে।".format(
              name, " (ID: {})".format(user_id) if user_id else "",
              len(use_files)))
    return redirect(url_for("persons"))



@app.route("/unknown/<int:uid>/merge", methods=["POST"])
@login_required
def merge_unknown(uid):
    """টিক দেওয়া ছবি (টিক না দিলে সব) আগের অচেনা/নাম দেওয়া প্রোফাইলে যোগ করে।"""
    target = request.form.get("merge_target", "")
    selected = [os.path.basename(f) for f in request.form.getlist("selected")]
    src_folder = os.path.join(UNKNOWN_DIR, str(uid))
    all_files = sorted(os.listdir(src_folder)) if os.path.isdir(src_folder) else []
    use_files = [f for f in selected if f in all_files] or all_files
    if not use_files or ":" not in target:
        flash("যোগ করার প্রোফাইল বাছুন")
        return redirect(url_for("unknown_profiles"))
    kind, _, target_id = target.partition(":")
    target_id = int(target_id) if target_id.isdigit() else None
    if target_id is None or (kind == "u" and target_id == uid):
        flash("যোগ করার প্রোফাইল বাছুন")
        return redirect(url_for("unknown_profiles"))
    if kind == "u":
        dst_folder = os.path.join(UNKNOWN_DIR, str(target_id))
        label = "অচেনা #{}".format(target_id)
    else:
        dst_folder = os.path.join(FACES_DIR, str(target_id))
        conn = get_db()
        person = conn.execute("SELECT name FROM persons WHERE id=?",
                              (target_id,)).fetchone()
        conn.close()
        label = person["name"] if person else "প্রোফাইল"
    os.makedirs(dst_folder, exist_ok=True)
    moved = 0
    for fn in use_files:
        dst = os.path.join(dst_folder, fn)
        if os.path.exists(dst):
            dst = os.path.join(dst_folder, "{}_{}".format(uid, fn))
        os.replace(os.path.join(src_folder, fn), dst)
        moved += 1
    if len(use_files) == len(all_files):
        conn = get_db()
        if kind == "u":
            conn.execute(
                "UPDATE entries SET name_snapshot=? WHERE name_snapshot=?",
                (label, "অচেনা #{}".format(uid)))
        else:
            conn.execute(
                "UPDATE entries SET person_id=?, name_snapshot=?"
                " WHERE name_snapshot=?",
                (target_id, label, "অচেনা #{}".format(uid)))
        conn.commit()
        conn.close()
    recompute_unknown(uid)
    if kind == "u":
        recompute_unknown(target_id)
    else:
        train_recognizer()
    flash("{}টি ছবি '{}' প্রোফাইলে যোগ হয়েছে".format(moved, label))
    return redirect(url_for("unknown_profiles"))



@app.route("/unknown/<int:uid>/recluster", methods=["POST"])
@login_required
def recluster_unknown(uid):
    created = recluster_profile(uid)
    if created:
        flash("ছবিগুলো ভাগ করে আরও {}টি প্রোফাইল বানানো হয়েছে".format(created))
    else:
        flash("ছবিগুলো একই ব্যক্তির বলেই মনে হচ্ছে, ভাগ করা হয়নি")
    return redirect(url_for("unknown_profiles"))


@app.route("/unknown/<int:uid>/delete", methods=["POST"])
@login_required
def delete_unknown(uid):
    conn = get_db()
    conn.execute("DELETE FROM unknown_profiles WHERE id=?", (uid,))
    conn.commit()
    conn.close()
    folder = os.path.join(UNKNOWN_DIR, str(uid))
    if os.path.isdir(folder):
        for fn in os.listdir(folder):
            os.remove(os.path.join(folder, fn))
        os.rmdir(folder)
    flash("অচেনা প্রোফাইল মুছে ফেলা হয়েছে")
    return redirect(url_for("unknown_profiles"))


@app.route("/unknown-photo/<int:uid>/<path:filename>")
@login_required
def unknown_photo(uid, filename):
    return send_from_directory(os.path.join(UNKNOWN_DIR, str(uid)),
                               os.path.basename(filename))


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
        CONFIG["unknown_match_cosine"] = min(0.9, max(
            0.2, request.form.get("unknown_match_cosine", type=float) or 0.42))
        CONFIG["recognize_cosine"] = min(0.9, max(
            0.3, request.form.get("recognize_cosine", type=float) or 0.50))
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
    <label>নাম চেনার কড়াকড়ি (0.3–0.9; বেশি = কড়া, ভুল নাম কম; কম = সহজে চেনে কিন্তু ভুল হতে পারে)</label>
    <input name="recognize_cosine" type="number" step="0.05" min="0.3" max="0.9" value="{rmatch}">
    <label>অচেনা প্রোফাইলে ছবি মেলানোর কড়াকড়ি (0.2–0.9; বেশি = একই মানুষের ছবি আলাদা প্রোফাইলে যেতে পারে, কম = দুই মানুষ এক প্রোফাইলে মিশতে পারে)</label>
    <input name="unknown_match_cosine" type="number" step="0.05" min="0.2" max="0.9" value="{umatch}">
    <label><input type="checkbox" name="log_unknown" style="width:auto" {unknown}>
      অচেনা মুখও এন্ট্রি লগে রাখুন (ছবিসহ)</label>
    <label>নতুন admin password (বদলাতে না চাইলে খালি রাখুন)</label>
    <input name="new_password" type="password">
    <button>সেভ করুন</button></form></div>
    """.format(online=online, total=total,
               cooldown=CONFIG["cooldown_minutes"],
               threshold=CONFIG["threshold"],
               detect=CONFIG.get("detect_threshold", 0.65),
               umatch=CONFIG.get("unknown_match_cosine", 0.42),
               rmatch=CONFIG.get("recognize_cosine", 0.50),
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

_instance_lock = None


def acquire_single_instance():
    """একই সফটওয়্যার দুইবার চালু হলে দ্বিতীয়টা থামিয়ে দেয়।"""
    global _instance_lock
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 50099))
        sock.listen(1)
    except OSError:
        print("Face Entry ইতিমধ্যে চলছে! আগের window-টা আগে বন্ধ করুন, "
              "তারপর আবার চালান।", flush=True)
        return False
    _instance_lock = sock
    return True


if __name__ == "__main__":
    if not acquire_single_instance():
        raise SystemExit(1)
    run_cleanup_in_background()
    manager.sync()
    if not os.environ.get("FACE_ENTRY_NO_BROWSER"):
        threading.Timer(1.5, lambda: webbrowser.open(
            "http://localhost:5000")).start()
    print("Face Entry চলছে: http://localhost:5000  (admin / admin123)")
    app.run(host="0.0.0.0", port=5000, threaded=True)
