import io
import os
import math
import base64
import random
import sys
import json
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageDraw
from flask import Flask, jsonify, request, render_template
from sqlalchemy import create_engine, text

from processing.minutiae import binarize_image, thin_image, extract_minutiae
from processing.match import match_minutiae
from processing.enhance import preprocess_real
from sensor.camera import CameraSensor
from sensor.usb_stub import UsbSensor

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", os.urandom(24))
camera_sensor  = CameraSensor()


# ─────────────────────────────────────────────
# DATABASE  (SQLite locally · PostgreSQL in prod)
# ─────────────────────────────────────────────

_db_url = os.environ.get("DATABASE_URL", "")

# Render exposes postgres:// — SQLAlchemy requires postgresql://
if _db_url.startswith("postgres://"):
    _db_url = _db_url.replace("postgres://", "postgresql://", 1)

if _db_url:
    engine   = create_engine(_db_url)
    _dialect = "postgresql"
else:
    _sqlite  = os.path.join(os.path.dirname(__file__), "biometrics.db")
    engine   = create_engine(
        f"sqlite:///{_sqlite}",
        connect_args={"check_same_thread": False},
    )
    _dialect = "sqlite"


def init_db():
    with engine.begin() as conn:
        if _dialect == "postgresql":
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS templates (
                    id            SERIAL PRIMARY KEY,
                    name          TEXT   NOT NULL,
                    enrolled_at   TEXT   NOT NULL,
                    source        TEXT   NOT NULL DEFAULT 'real',
                    endings       TEXT   NOT NULL DEFAULT '[]',
                    bifurcations  TEXT   NOT NULL DEFAULT '[]',
                    raw_img       TEXT
                )
            """))
        else:
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS templates (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    name          TEXT    NOT NULL,
                    enrolled_at   TEXT    NOT NULL,
                    source        TEXT    NOT NULL DEFAULT 'real',
                    endings       TEXT    NOT NULL DEFAULT '[]',
                    bifurcations  TEXT    NOT NULL DEFAULT '[]',
                    raw_img       TEXT
                )
            """))


def db_insert(conn, sql, params):
    """Insert a row and return its new id (works for both dialects)."""
    if _dialect == "postgresql":
        row = conn.execute(text(sql + " RETURNING id"), params).fetchone()
        return row[0]
    result = conn.execute(text(sql), params)
    return result.lastrowid


init_db()


# ─────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────

def numpy_to_base64_png(img_array):
    img = Image.fromarray(img_array.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ─────────────────────────────────────────────
# SYNTHETIC FINGERPRINT ENGINE
# ─────────────────────────────────────────────

def generate_synthetic_fingerprint(pattern_type="loop", condition="normal",
                                    add_pores=True, seed=None):
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    width, height = 200, 200
    x = np.linspace(-1, 1, width)
    y = np.linspace(-1, 1, height)
    X, Y = np.meshgrid(x, y)

    core  = (0.0, 0.1)
    theta = np.zeros_like(X)

    if pattern_type == "loop":
        theta = 0.5 * np.arctan2(Y - core[1], X - core[0]) + np.pi / 4
    elif pattern_type == "whorl":
        theta = np.arctan2(Y - core[1], X - core[0]) + np.pi / 2
    else:
        theta = np.arctan(1.5 * np.cos(X * np.pi / 2) * (1.0 - (Y + 1) / 2))

    frequency = 32.0
    ridges    = np.cos(frequency * (X * np.cos(theta) + Y * np.sin(theta)))
    img_data  = ((ridges + 1.0) / 2.0 * 255).astype(np.uint8)

    noise    = np.random.normal(0, 25, img_data.shape).astype(np.int16)
    img_data = np.clip(img_data.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if condition == "dry":
        mask = np.random.rand(*img_data.shape) > 0.85
        img_data[mask] = 255
    elif condition == "wet":
        img_data = (img_data < 160).astype(np.uint8) * 255
        img_data = 255 - img_data
    elif condition == "scarred":
        draw_img = Image.fromarray(img_data)
        draw     = ImageDraw.Draw(draw_img)
        draw.line([(30, 40), (100, 110), (170, 120)], fill=240, width=5)
        img_data = np.array(draw_img)

    pores = []
    if add_pores and condition != "wet":
        ridge_indices = np.argwhere(img_data < 100)
        if len(ridge_indices) > 0:
            num_pores = min(40, len(ridge_indices))
            selected  = random.sample(list(ridge_indices), num_pores)
            for r, c in selected:
                if 5 < r < height - 5 and 5 < c < width - 5:
                    img_data[r, c] = 255
                    pores.append({"x": int(c), "y": int(r)})

    return img_data, theta, pores


# ─────────────────────────────────────────────
# ROUTES — pages
# ─────────────────────────────────────────────

@app.route("/")
def dashboard():
    return render_template("index.html")


# ─────────────────────────────────────────────
# ROUTES — fingerprint processing
# ─────────────────────────────────────────────

@app.route("/api/generate", methods=["POST"])
def api_generate():
    data         = request.json or {}
    pattern_type = data.get("pattern_type", "loop")
    condition    = data.get("condition", "normal")
    add_pores    = data.get("pores", True)
    seed         = data.get("seed", 42)

    raw_img, _, pores = generate_synthetic_fingerprint(
        pattern_type, condition, add_pores, seed
    )
    bin_img    = binarize_image(raw_img)
    thinned    = thin_image(bin_img)
    endings, bifurcations = extract_minutiae(thinned)

    singularities = []
    if pattern_type == "loop":
        singularities = [
            {"x": 100, "y": 110, "type": "core"},
            {"x": 60,  "y": 150, "type": "delta"},
        ]
    elif pattern_type == "whorl":
        singularities = [
            {"x": 100, "y": 110, "type": "core"},
            {"x": 60,  "y": 150, "type": "delta"},
            {"x": 140, "y": 150, "type": "delta"},
        ]

    return jsonify({
        "raw_img":       numpy_to_base64_png(raw_img),
        "bin_img":       numpy_to_base64_png(bin_img),
        "thinned_img":   numpy_to_base64_png(thinned),
        "pores":         pores,
        "endings":       endings,
        "bifurcations":  bifurcations,
        "singularities": singularities,
        "source":        "synthetic",
    })


@app.route("/api/ingest", methods=["POST"])
def api_ingest():
    data      = request.json or {}
    b64_image = data.get("image", "")

    if not b64_image:
        return jsonify({"error": "No image data provided"}), 400

    try:
        img_array = camera_sensor.decode_base64(b64_image)
    except Exception as e:
        return jsonify({"error": f"Could not decode image: {e}"}), 400

    raw_gray, enhanced, binary = preprocess_real(img_array)
    thinned = thin_image(binary)
    endings, bifurcations = extract_minutiae(thinned)

    return jsonify({
        "raw_img":      numpy_to_base64_png(raw_gray),
        "bin_img":      numpy_to_base64_png(binary),
        "thinned_img":  numpy_to_base64_png(thinned),
        "enhanced_img": numpy_to_base64_png(enhanced),
        "pores":        [],
        "endings":      endings,
        "bifurcations": bifurcations,
        "singularities": [],
        "source":        "real",
    })


@app.route("/api/match", methods=["POST"])
def api_match():
    data         = request.json or {}
    template_pts = data.get("template_endings", []) + data.get("template_bifurcations", [])
    query_pts    = data.get("query_endings",   []) + data.get("query_bifurcations",   [])
    tx  = float(data.get("translation_x", 0))
    ty  = float(data.get("translation_y", 0))
    rot = float(data.get("rotation", 0))

    matched_pairs, score = match_minutiae(template_pts, query_pts, tx, ty, rot)

    return jsonify({
        "matched_pairs": matched_pairs,
        "score":         round(score, 2),
        "match_verdict": score >= 35.0,
    })


# ─────────────────────────────────────────────
# ROUTES — database / enrolment
# ─────────────────────────────────────────────

@app.route("/api/enroll", methods=["POST"])
def api_enroll():
    data = request.json or {}
    name = data.get("name", "").strip()
    if not name:
        return jsonify({"error": "Name is required"}), 400

    endings      = data.get("endings", [])
    bifurcations = data.get("bifurcations", [])
    if not endings and not bifurcations:
        return jsonify({"error": "No minutiae — capture a fingerprint first"}), 400

    ts     = datetime.now(timezone.utc).isoformat()
    params = {
        "name":         name,
        "enrolled_at":  ts,
        "source":       data.get("source", "real"),
        "endings":      json.dumps(endings),
        "bifurcations": json.dumps(bifurcations),
        "raw_img":      data.get("raw_img"),
    }

    with engine.begin() as conn:
        user_id = db_insert(
            conn,
            "INSERT INTO templates (name, enrolled_at, source, endings, bifurcations, raw_img) "
            "VALUES (:name, :enrolled_at, :source, :endings, :bifurcations, :raw_img)",
            params,
        )

    return jsonify({
        "id":             user_id,
        "name":           name,
        "enrolled_at":    ts,
        "minutiae_count": len(endings) + len(bifurcations),
    })


@app.route("/api/users", methods=["GET"])
def api_users():
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT id, name, enrolled_at, source, endings, bifurcations "
                 "FROM templates ORDER BY enrolled_at DESC")
        ).fetchall()

    return jsonify([
        {
            "id":             r[0],
            "name":           r[1],
            "enrolled_at":    r[2],
            "source":         r[3],
            "minutiae_count": len(json.loads(r[4])) + len(json.loads(r[5])),
        }
        for r in rows
    ])


@app.route("/api/users/<int:user_id>", methods=["DELETE"])
def api_delete_user(user_id):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM templates WHERE id = :id"), {"id": user_id})
    return jsonify({"deleted": user_id})


@app.route("/api/verify", methods=["POST"])
def api_verify():
    data    = request.json or {}
    user_id = data.get("user_id")
    if not user_id:
        return jsonify({"error": "user_id is required"}), 400

    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT id, name, endings, bifurcations FROM templates WHERE id = :id"),
            {"id": user_id},
        ).fetchone()

    if not row:
        return jsonify({"error": f"User {user_id} not found"}), 404

    template_pts = json.loads(row[2]) + json.loads(row[3])
    query_pts    = data.get("query_endings", []) + data.get("query_bifurcations", [])
    tx  = float(data.get("translation_x", 0))
    ty  = float(data.get("translation_y", 0))
    rot = float(data.get("rotation", 0))

    matched_pairs, score = match_minutiae(template_pts, query_pts, tx, ty, rot)

    return jsonify({
        "user_id":       row[0],
        "user_name":     row[1],
        "matched_pairs": matched_pairs,
        "score":         round(score, 2),
        "match_verdict": score >= 35.0,
    })


# ─────────────────────────────────────────────
# ROUTES — sensor status
# ─────────────────────────────────────────────

@app.route("/api/sensor/status", methods=["GET"])
def sensor_status():
    usb = UsbSensor()
    return jsonify({
        "camera":      True,
        "usb":         usb.available,
        "usb_message": usb.status_message,
    })


# ─────────────────────────────────────────────
# ENTRY POINT  (local dev only)
# Render/Railway use the Procfile → gunicorn
# ─────────────────────────────────────────────

if __name__ == "__main__":
    port    = int(os.environ.get("PORT", 5000))
    use_ssl = "--ssl" in sys.argv
    host    = "0.0.0.0" if use_ssl or "--host" in sys.argv else "127.0.0.1"

    if use_ssl:
        print(f"\n  HTTPS on — accept the self-signed cert warning in your browser.")
        print(f"  Phone: https://<your-PC-IP>:{port}\n")
        app.run(host=host, port=port, debug=True, ssl_context="adhoc")
    else:
        print(f"\n  Running on http://127.0.0.1:{port}")
        print(f"  For phone camera access: python app.py --ssl\n")
        app.run(host=host, port=port, debug=True)
