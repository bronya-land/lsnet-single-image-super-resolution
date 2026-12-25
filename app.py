"""LSNet 轻量单图超分系统（低分辨率输入 → ×4 高分辨率输出）。

运行：
    .venv\\Scripts\\python.exe app.py --port 8000
浏览器打开 http://127.0.0.1:8000/

系统只做 LR → HR 重建，不在界面里做 B/D/H 或 Bicubic 对比；
用户选择图片后先预览原图，点击“开始超分”后才请求模型并显示结果。
模型对比、PSNR/SSIM 等实验结论放在课程报告与 results/ 中。
"""

from __future__ import annotations

import argparse
import base64
import cgi
import hashlib
import hmac
import io
import json
import re
import secrets
import sqlite3
import sys
import threading
import time
from datetime import datetime
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models import build_model

SCALE = 4
MODEL_NAME = "LSNet-B"
MODEL_META = {
    "name": MODEL_NAME,
    "params": 282224,
    "macs": "1,153.7 M",
    "gpu_ms": "1.00",
    "tag": "残差基线",
    "desc": "3×RB，Conv-ReLU-Conv + 恒等残差；同参数预算下训练最稳定。",
}
MAX_INPUT_SIDE = 1024
MIN_INPUT_SIDE = 8

SESSION_COOKIE = "lsnet_session"
SESSION_TTL = 7 * 24 * 3600
PBKDF2_ITERATIONS = 200_000
USERNAME_RE = re.compile(r"^[\w\u4e00-\u9fff]{3,24}$")

DATA_DIR = ROOT / "data"
OUTPUT_DIR = DATA_DIR / "outputs"
DB_PATH = DATA_DIR / "app.db"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# database
# ---------------------------------------------------------------------------
def _db() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH, timeout=10)


def init_db() -> None:
    """Create auth tables and migrate the LR→HR history schema to per-user rows."""
    with _db() as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='history'"
        ).fetchone()
        if exists:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(history)")}
            if "out_width" not in cols:
                conn.execute("DROP TABLE IF EXISTS history_legacy")
                conn.execute("ALTER TABLE history RENAME TO history_legacy")
            elif "user_id" not in cols:
                conn.execute("ALTER TABLE history ADD COLUMN user_id INTEGER")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                created_at TEXT NOT NULL,
                model TEXT NOT NULL,
                filename TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                out_width INTEGER NOT NULL,
                out_height INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                output_path TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at INTEGER NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_history_user_id ON history(user_id, id DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id)")
        conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (int(time.time()),))
        conn.commit()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt_hex, digest_hex = encoded.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex),
            int(iterations),
        ).hex()
        return hmac.compare_digest(candidate, digest_hex)
    except (ValueError, TypeError):
        return False


def create_user(username: str, password: str) -> dict:
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with _db() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, hash_password(password), created_at),
            )
            conn.commit()
            return {"id": int(cur.lastrowid), "username": username, "created_at": created_at}
    except sqlite3.IntegrityError as exc:
        raise ValueError("用户名已存在") from exc


def authenticate_user(username: str, password: str) -> dict | None:
    with _db() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, created_at FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    if row is None or not verify_password(password, row[2]):
        return None
    return {"id": int(row[0]), "username": row[1], "created_at": row[3]}


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    with _db() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (
                hashlib.sha256(token.encode("ascii")).hexdigest(), user_id,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"), now + SESSION_TTL,
            ),
        )
        conn.commit()
    return token


def get_user_by_token(token: str | None) -> dict | None:
    if not token:
        return None
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """SELECT u.id, u.username, u.created_at
               FROM sessions s JOIN users u ON u.id = s.user_id
               WHERE s.token_hash = ? AND s.expires_at > ?""",
            (hashlib.sha256(token.encode("ascii", errors="ignore")).hexdigest(), int(time.time())),
        ).fetchone()
    return dict(row) if row else None


def delete_session(token: str | None) -> None:
    if not token:
        return
    with _db() as conn:
        conn.execute(
            "DELETE FROM sessions WHERE token_hash = ?",
            (hashlib.sha256(token.encode("ascii", errors="ignore")).hexdigest(),),
        )
        conn.commit()


def add_history(record: dict) -> int:
    with _db() as conn:
        cur = conn.execute(
            """INSERT INTO history
               (user_id, created_at, model, filename, width, height, out_width, out_height,
                latency_ms, output_path)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record["user_id"], record["created_at"], record["model"], record["filename"],
                record["width"], record["height"], record["out_width"],
                record["out_height"], record["latency_ms"], record["output_path"],
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_history(user_id: int, limit: int = 8) -> list[dict]:
    limit = max(1, min(int(limit), 100))
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM history WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    items = [dict(r) for r in rows]
    for item in items:
        p = Path(item["output_path"])
        item["output_url"] = f"/outputs/{p.name}" if p.name else ""
    return items


def get_history_count(user_id: int) -> int:
    with _db() as conn:
        return int(conn.execute(
            "SELECT COUNT(*) FROM history WHERE user_id = ?", (user_id,)
        ).fetchone()[0])


def forget_history(user_id: int) -> int:
    with _db() as conn:
        rows = conn.execute(
            "SELECT output_path FROM history WHERE user_id = ?", (user_id,)
        ).fetchall()
        conn.execute("DELETE FROM history WHERE user_id = ?", (user_id,))
        conn.commit()
    for (raw_path,) in rows:
        try:
            path = Path(raw_path).resolve()
            if path.parent == OUTPUT_DIR.resolve() and path.is_file():
                path.unlink()
        except OSError:
            pass
    return len(rows)


def user_owns_output(user_id: int, filename: str) -> bool:
    path = str(OUTPUT_DIR / filename)
    with _db() as conn:
        row = conn.execute(
            "SELECT 1 FROM history WHERE user_id = ? AND output_path = ? LIMIT 1",
            (user_id, path),
        ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------
class ModelStore:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._model: torch.nn.Module | None = None
        self._lock = threading.Lock()

    def get(self) -> torch.nn.Module:
        with self._lock:
            if self._model is None:
                ckpt_path = ROOT / "runs100k" / MODEL_NAME / "best.pth"
                if not ckpt_path.exists():
                    raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
                model = build_model(MODEL_NAME, scale=SCALE)
                checkpoint = torch.load(ckpt_path, map_location="cpu")
                model.load_state_dict(checkpoint["model"])
                model.eval().to(self.device)
                self._model = model
            return self._model

    def warmup(self) -> None:
        """Initialize CUDA kernels so the first real request is not 200+ ms."""
        model = self.get()
        with torch.inference_mode():
            dummy = torch.zeros(1, 1, 64, 64, device=self.device)
            model(dummy)


def super_resolve(store: ModelStore, img: Image.Image) -> tuple[Image.Image, float]:
    """Run LSNet on an LR RGB image and return a 4× RGB image + latency."""
    w, h = img.size
    if min(w, h) < MIN_INPUT_SIDE:
        raise ValueError(f"输入太小：最短边需 >= {MIN_INPUT_SIDE} 像素")
    if max(w, h) > MAX_INPUT_SIDE:
        raise ValueError(f"输入太大：最长边请 <= {MAX_INPUT_SIDE} 像素")

    ycbcr = np.asarray(img.convert("YCbCr"), dtype=np.uint8)
    y = torch.from_numpy(ycbcr[:, :, 0].astype(np.float32) / 255.0)
    y = y.unsqueeze(0).unsqueeze(0)

    pad_h = (-h) % SCALE
    pad_w = (-w) % SCALE
    if pad_h or pad_w:
        y = F.pad(y, (0, pad_w, 0, pad_h), mode="replicate")
    y = y.to(store.device)

    model = store.get()
    with torch.inference_mode():
        if store.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(y).clamp(0, 1)
        if store.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

    out = out[..., : h * SCALE, : w * SCALE]
    out = (out.squeeze().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    cb = Image.fromarray(ycbcr[:, :, 1]).resize((w * SCALE, h * SCALE), Image.BICUBIC)
    cr = Image.fromarray(ycbcr[:, :, 2]).resize((w * SCALE, h * SCALE), Image.BICUBIC)
    merged = np.stack([out, np.asarray(cb), np.asarray(cr)], axis=-1)
    sr = Image.fromarray(merged, mode="YCbCr").convert("RGB")
    return sr, latency_ms


def data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def run_once(store: ModelStore, img: Image.Image, filename: str,
             save: bool = True) -> dict:
    sr, latency_ms = super_resolve(store, img)
    out_path = ""
    output_url = ""
    if save:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = OUTPUT_DIR / f"{stamp}_x4.png"
        sr.save(path)
        out_path = str(path)
        output_url = f"/outputs/{path.name}"
    return {
        "model": MODEL_NAME,
        "filename": filename,
        "input": {"width": img.width, "height": img.height},
        "output": {"width": img.width * SCALE, "height": img.height * SCALE},
        "latency_ms": round(latency_ms, 2),
        "images": {"lr": data_url(img), "sr": data_url(sr)},
        "output_path": out_path,
        "output_url": output_url,
    }


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LSNet · 轻量单图超分系统</title>
<style>
:root{--bg:#f3f5fb;--card:#fff;--ink:#162033;--muted:#6b7587;--brand:#335cff;--brand2:#6f8cff;--line:#e5e9f2;--ok:#0f9d78;--shadow:0 12px 40px rgba(27,45,94,.08)}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(1200px 500px at 10% -10%,#dfe7ff 0,transparent 60%),var(--bg);color:var(--ink);font:15px/1.55 "Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.app{max-width:1240px;margin:0 auto;padding:26px 24px 40px}
header{display:flex;align-items:flex-end;justify-content:space-between;gap:20px;margin-bottom:18px}
.brand{display:flex;align-items:center;gap:12px}.logo{width:42px;height:42px;border-radius:13px;background:linear-gradient(135deg,var(--brand),var(--brand2));box-shadow:0 8px 20px rgba(51,92,255,.3);display:grid;place-items:center;color:#fff;font-weight:800;font-size:18px}
h1{font-size:24px;margin:0;letter-spacing:.2px}.sub{color:var(--muted);font-size:13px;margin-top:3px}
.badge{font-size:12px;color:#335cff;background:#e9efff;border:1px solid #d6e1ff;padding:5px 10px;border-radius:999px;white-space:nowrap}
.layout{display:grid;grid-template-columns:355px 1fr;gap:18px;align-items:start}
.card{background:var(--card);border:1px solid var(--line);border-radius:18px;box-shadow:var(--shadow)}
.left{padding:18px}.right{padding:18px;min-height:520px}
h2{font-size:14px;text-transform:uppercase;letter-spacing:.9px;color:var(--muted);margin:0 0 12px}
.drop{border:1.5px dashed #b9c6e4;border-radius:14px;padding:22px 14px;text-align:center;background:#f8faff;cursor:pointer;transition:.2s}
.drop.drag{border-color:var(--brand);background:#eef3ff}.drop .icon{font-size:28px}.drop b{color:var(--brand)}.drop p{margin:6px 0 0;color:var(--muted);font-size:12px}
.modelcard{border:1.5px solid #d6e1ff;border-radius:13px;padding:11px 13px;background:#f8faff}
.modelcard .row{display:flex;align-items:center;justify-content:space-between;gap:8px}.modelcard .name{font-weight:750;font-size:14px}.modelcard .tag{font-size:10px;color:#335cff;background:#e9efff;padding:2px 7px;border-radius:999px}
.modelcard .desc{font-size:11.5px;color:var(--muted);margin-top:5px;line-height:1.5}.modelcard .num{font-variant-numeric:tabular-nums;font-size:11px;color:#8a94a6;margin-top:6px}
button{border:0;border-radius:12px;font:inherit;cursor:pointer}.run{width:100%;padding:12px;margin-top:14px;background:linear-gradient(135deg,var(--brand),var(--brand2));color:#fff;font-weight:700;letter-spacing:.4px;box-shadow:0 10px 20px rgba(51,92,255,.22)}
.run:disabled{opacity:.55;cursor:not-allowed}.hint{font-size:11.5px;color:var(--muted);margin-top:9px;line-height:1.55}
.actions{display:flex;gap:8px;margin-top:10px}.ghost{flex:1;padding:9px;border:1px solid var(--line);background:#fff;color:#335cff;font-size:12px}.ghost.muted{color:#8a94a6}
.preview{display:none;grid-template-columns:1fr 1fr;gap:12px;margin-top:4px}.preview.single{grid-template-columns:minmax(0,1fr);max-width:560px}.preview.single .shot.out{display:none}.shot{border:1px solid var(--line);border-radius:13px;overflow:hidden;background:#f7f8fb}
.shot .cap{display:flex;justify-content:space-between;gap:8px;padding:7px 9px;font-size:11.5px;color:var(--muted);background:#fff;border-bottom:1px solid var(--line)}
.shot img{display:block;width:100%;height:310px;object-fit:contain;background:#eef1f7}.shot.out .cap{color:#0f7f62}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:14px 0}.metric{border:1px solid var(--line);border-radius:12px;padding:10px 12px;background:#fbfcff}
.metric .k{font-size:10.5px;color:var(--muted);letter-spacing:.5px}.metric .v{font-size:19px;font-weight:750;font-variant-numeric:tabular-nums;margin-top:2px}.metric .d{font-size:10.5px;color:var(--ok);margin-top:2px}
.meta{display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);font-size:11.5px;margin-top:4px;min-height:18px}
.empty{display:grid;place-items:center;height:330px;color:#9aa4b6;text-align:center;border:1px dashed var(--line);border-radius:14px;background:#fbfcff;padding:20px}
.resultbar{display:flex;justify-content:flex-end;margin-top:10px}.dl{display:none;text-decoration:none;color:#fff;background:#0f9d78;padding:8px 14px;border-radius:10px;font-size:12px;font-weight:650}
table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;padding:8px 6px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:600;font-size:10.5px;letter-spacing:.4px}td.num{font-variant-numeric:tabular-nums}
.two{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:18px}.card.pad{padding:18px}
.foot{color:#9aa4b6;font-size:11.5px;text-align:center;margin-top:20px}
.err{color:#c0392b;background:#fff2f0;border:1px solid #ffd6cf;padding:9px 11px;border-radius:10px;font-size:12px;margin-top:10px;display:none}
.headright{display:flex;align-items:center;justify-content:flex-end;gap:10px;flex-wrap:wrap}
.usernav{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.navbtn{padding:7px 12px;border:1px solid var(--line);border-radius:10px;background:#fff;color:var(--ink);font-size:12px}
.navbtn.primary{background:linear-gradient(135deg,var(--brand),var(--brand2));color:#fff;border-color:transparent;box-shadow:0 6px 14px rgba(51,92,255,.18)}
.userchip{font-size:12px;color:#335cff;background:#eef3ff;border:1px solid #d6e1ff;padding:6px 10px;border-radius:999px;max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
[hidden]{display:none!important}
.modal{position:fixed;inset:0;background:rgba(16,24,40,.45);z-index:20;display:grid;place-items:center;padding:20px}
.modal-card{width:min(440px,100%);background:#fff;border-radius:18px;padding:22px;box-shadow:0 24px 70px rgba(15,23,42,.3);max-height:90vh;overflow:auto}
.modal-card.wide{width:min(880px,100%)}
.modal-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px}
.modal-head h2{margin:0;font-size:16px;letter-spacing:.2px;color:var(--ink);text-transform:none}
.x{border:0;background:#f2f4f9;color:#6b7587;width:30px;height:30px;border-radius:50%;font-size:18px;line-height:1}
.tabs{display:flex;gap:8px;margin-bottom:14px}.tab{flex:1;padding:9px 6px;border:1px solid var(--line);background:#fff;border-radius:10px;font-size:13px;color:var(--muted)}
.tab.active{background:#eef3ff;color:#335cff;border-color:#c9d8ff;font-weight:700}
.field{display:block;margin-top:11px;font-size:12px;color:#4a5568}.field input{display:block;width:100%;margin-top:5px;padding:10px 11px;border:1px solid var(--line);border-radius:10px;font:inherit;font-size:13px;outline:none;background:#fbfcff}
.field input:focus{border-color:#9db5ff;box-shadow:0 0 0 3px rgba(51,92,255,.1)}
.modal .run{margin-top:16px}
.centerbar{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:12px 0;flex-wrap:wrap}.centerbar .ghost{flex:0 0 auto;padding:7px 11px}
.tablewrap{overflow:auto;max-height:48vh;border:1px solid var(--line);border-radius:12px;background:#fff}.tablewrap table{font-size:12px}.tablewrap td,.tablewrap th{white-space:nowrap}.tablewrap .empty{height:120px;border:0}
a.link{color:#335cff;text-decoration:none}
@media(max-width:980px){.layout{grid-template-columns:1fr}.two{grid-template-columns:1fr}.preview{grid-template-columns:1fr}.shot img{height:300px}.headright{justify-content:flex-start}}
</style>
</head>
<body>
<div class="app">
<header>
  <div class="brand"><div class="logo">LS</div><div><h1>LSNet 轻量单图超分系统</h1><div class="sub">Low-Resolution → High-Resolution · ×4 · Y-channel</div></div></div>
  <div class="headright">
    <div class="badge" id="badge">LSNet-B · 282,224 params</div>
    <div class="usernav" id="usernav"></div>
  </div>
</header>

<div class="layout">
  <section class="card left">
    <h2>低分辨率输入</h2>
    <div class="drop" id="drop">
      <div class="icon">🖼️</div>
      <div>拖拽低清图片到这里，或 <b>点击选择</b></div>
      <p>支持 PNG / JPG；上传后先预览原图，点击“开始超分”生成 ×4 高清图</p>
      <input id="file" type="file" accept="image/png,image/jpeg" hidden>
    </div>
    <div class="err" id="err"></div>

    <h2 style="margin-top:16px">重建模型</h2>
    <div class="modelcard">
      <div class="row"><span class="name">LSNet-B</span><span class="tag">残差基线</span></div>
      <div class="desc">3×RB，Conv-ReLU-Conv + 恒等残差；同参数预算下训练最稳定。</div>
      <div class="num">282,224 params · 1,153.7 M MACs · 1.00 ms</div>
    </div>

    <button class="run" id="run" disabled>开始超分</button>
    <div class="hint">先选择低清图，确认左侧原图预览；点击“开始超分”后再执行 ×4 重建。系统内不展示 PSNR/SSIM 或模型对比，实验对比见课程报告。</div>
    <div class="hint" id="loginHint">未登录：请先登录，登录后可执行超分并保存自己的历史记录。</div>
    <div class="actions">
      <button class="ghost" id="sample">加载低清示例</button>
      <button class="ghost muted" id="clear">清空我的历史</button>
    </div>
  </section>

  <section class="card right">
    <div class="metrics">
      <div class="metric"><div class="k">输入尺寸</div><div class="v" id="min">—</div><div class="d">低分辨率</div></div>
      <div class="metric"><div class="k">输出尺寸</div><div class="v" id="mout">—</div><div class="d">×4 高分辨率</div></div>
      <div class="metric"><div class="k">推理延迟</div><div class="v" id="mlat">—</div><div class="d">单张 · 模型前向</div></div>
      <div class="metric"><div class="k">放大倍数</div><div class="v" id="mscale">×4</div><div class="d">固定比例</div></div>
    </div>
    <div class="meta" id="meta">等待输入…</div>
    <div class="preview single" id="preview">
      <div class="shot"><div class="cap"><span>低分辨率输入</span><span id="cap-lr">—</span></div><img id="img-lr" alt="LR"></div>
      <div class="shot out"><div class="cap"><span>高分辨率输出</span><span id="cap-sr">—</span></div><img id="img-sr" alt="HR"></div>
    </div>
    <div class="empty" id="empty">上传一张低分辨率图片，先预览原图；点击“开始超分”生成 ×4 高清图。</div>
    <div class="resultbar"><a class="dl" id="download" download>下载 HR</a></div>
  </section>
</div>

<div class="two">
  <section class="card pad"><h2>个人中心</h2><div id="profileBox" class="hint" style="font-size:12.5px;color:#4a5568">未登录</div><div class="actions"><button class="ghost" id="profileBtn">登录 / 注册</button></div></section>
  <section class="card pad"><h2>系统说明</h2><div id="arch" class="hint" style="font-size:12.5px;color:#4a5568"></div></section>
</div>
<div class="foot">LSNet · 课程设计演示系统 · 输入低清图，输出 ×4 高清图 · 数据与权重仅保存在本机</div>

<div class="modal" id="authModal" hidden>
  <div class="modal-card" role="dialog" aria-modal="true" aria-labelledby="authTitle">
    <div class="modal-head"><h2 id="authTitle">账号</h2><button class="x" id="authClose" type="button" aria-label="关闭">×</button></div>
    <div class="tabs"><button class="tab active" id="tabLogin" type="button">登录</button><button class="tab" id="tabRegister" type="button">注册</button></div>
    <div class="err" id="authErr"></div>
    <form id="authForm">
      <label class="field">用户名<input id="authUser" type="text" autocomplete="username" maxlength="24" required></label>
      <label class="field">密码<input id="authPass" type="password" autocomplete="current-password" maxlength="64" required></label>
      <label class="field" id="confirmWrap" hidden>确认密码<input id="authPass2" type="password" autocomplete="new-password" maxlength="64"></label>
      <button class="run" id="authSubmit" type="submit">登录</button>
    </form>
    <div class="hint">用户名 3–24 位，支持中文、字母、数字、下划线；密码至少 6 位。</div>
  </div>
</div>

<div class="modal" id="centerModal" hidden>
  <div class="modal-card wide" role="dialog" aria-modal="true" aria-labelledby="centerTitle">
    <div class="modal-head"><h2 id="centerTitle">个人中心</h2><button class="x" id="centerClose" type="button" aria-label="关闭">×</button></div>
    <div class="hint" id="centerUser"></div>
    <div class="centerbar"><span class="mutedtext" id="histCount"></span><span><button class="ghost" id="refreshBtn" type="button">刷新</button><button class="ghost" id="centerClear" type="button" style="margin-left:8px">清空历史</button></span></div>
    <div id="history" class="tablewrap"><div class="empty" style="height:120px">暂无记录</div></div>
  </div>
</div>
</div>

<script>
const INFO = __INFO__;
const state = {busy: false, file: null, name: "", lrUrl: null};
const auth = {user: null, mode: "login", busy: false};
const $ = id => document.getElementById(id);
function esc(value){
  return String(value == null ? "" : value).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function renderInfo(){
  $("badge").textContent = INFO.model + " · " + INFO.params.toLocaleString() + " params";
  $("arch").innerHTML = `<b>${INFO.model}</b> · ${INFO.tag}<br>${INFO.desc}<br><br>参数量 ${INFO.params.toLocaleString()}；MACs ${INFO.macs} @64²；本机 GPU 单图延迟约 ${INFO.gpu_ms} ms。<br><br>系统只执行 LR → HR 重建；B/D/H 与 Bicubic 的对比、PSNR/SSIM 结论保留在课程报告和 results/ 中。`;
}
function err(msg){const e=$("err");e.textContent=msg;e.style.display=msg?"block":"none";}
function renderAuth(){
  const nav=$("usernav"), box=$("profileBox");
  if(auth.user){
    nav.innerHTML=`<span class="userchip">👤 ${esc(auth.user.username)}</span><button class="navbtn" id="centerBtn" type="button">个人中心</button><button class="navbtn" id="logoutBtn" type="button">退出</button>`;
    $("centerBtn").onclick=openCenter; $("logoutBtn").onclick=logout;
    box.innerHTML=`已登录：<b>${esc(auth.user.username)}</b><br>注册时间：${esc(auth.user.created_at||"—")}<br>历史记录仅本人可见；点击“打开个人中心”查看。`;
    $("profileBtn").textContent="打开个人中心"; $("profileBtn").onclick=openCenter;
    $("loginHint").textContent="已登录："+auth.user.username+"。可上传低清图并点击“开始超分”，结果会保存到个人历史。";
  }else{
    nav.innerHTML=`<button class="navbtn primary" id="loginBtn" type="button">登录 / 注册</button>`;
    $("loginBtn").onclick=()=>openAuth("login");
    box.textContent="未登录。登录后可执行超分、保存自己的历史记录，并在个人中心查看。";
    $("profileBtn").textContent="登录 / 注册"; $("profileBtn").onclick=()=>openAuth("login");
    $("loginHint").textContent="未登录：请先登录，登录后可执行超分并保存自己的历史记录。";
  }
}
function openAuth(mode){
  auth.mode = mode || "login";
  $("authModal").hidden=false; $("centerModal").hidden=true;
  $("authErr").style.display="none"; $("authForm").reset();
  $("confirmWrap").hidden = auth.mode !== "register";
  $("tabLogin").classList.toggle("active", auth.mode==="login");
  $("tabRegister").classList.toggle("active", auth.mode==="register");
  $("authTitle").textContent = auth.mode==="register" ? "注册账号" : "登录";
  $("authSubmit").textContent = auth.mode==="register" ? "注册并登录" : "登录";
  $("authPass").autocomplete = auth.mode==="register" ? "new-password" : "current-password";
  $("authUser").focus();
}
function closeAuth(){ $("authModal").hidden=true; }
async function submitAuth(event){
  event.preventDefault(); if(auth.busy) return;
  const username=$("authUser").value.trim(), password=$("authPass").value;
  const errBox=$("authErr");
  const showError = msg => { errBox.textContent=msg; errBox.style.display=msg?"block":"none"; };
  showError("");
  if(!username || !password){ showError("请输入用户名和密码"); return; }
  if(auth.mode==="register"){
    if(password.length<6){ showError("密码至少 6 位"); return; }
    if(password!==$("authPass2").value){ showError("两次输入的密码不一致"); return; }
  }
  auth.busy=true; $("authSubmit").disabled=true;
  try{
    const url = auth.mode==="register" ? "/api/register" : "/api/login";
    const r=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({username,password})});
    const d=await r.json().catch(()=>({}));
    if(!r.ok) throw new Error(d.error || ("HTTP "+r.status));
    auth.user=d.user; closeAuth(); renderAuth();
    if(!$("centerModal").hidden) history();
  }catch(e){ showError(e.message); }
  finally{ auth.busy=false; $("authSubmit").disabled=false; }
}
async function logout(){
  try{ await fetch("/api/logout",{method:"POST"}); }catch(e){}
  auth.user=null; $("centerModal").hidden=true; renderAuth();
  $("history").innerHTML='<div class="empty" style="height:120px">暂无记录</div>';
  $("histCount").textContent="";
}
function openCenter(){
  if(!auth.user){ openAuth("login"); return; }
  $("authModal").hidden=true; $("centerModal").hidden=false;
  $("centerUser").innerHTML=`已登录：<b>${esc(auth.user.username)}</b> · 注册于 ${esc(auth.user.created_at||"—")}`;
  history();
}
async function loadAuth(){
  try{
    const r=await fetch("/api/me");
    if(r.ok){ const d=await r.json(); auth.user=d.user||null; }
    else { auth.user=null; }
  }catch(e){ auth.user=null; }
  renderAuth();
  if(auth.user) history();
}
function showResult(data){
  $("min").textContent=data.input.width+"×"+data.input.height;
  $("mout").textContent=data.output.width+"×"+data.output.height;
  $("mlat").textContent=data.latency_ms.toFixed(1)+" ms";
  $("mscale").textContent="×"+INFO.scale;
  $("meta").textContent=`${INFO.model} · ${data.filename} · ${data.input.width}×${data.input.height} → ${data.output.width}×${data.output.height}`;
  $("img-lr").src=data.images.lr; $("img-sr").src=data.images.sr;
  $("cap-lr").textContent=data.input.width+"×"+data.input.height;
  $("cap-sr").textContent=data.output.width+"×"+data.output.height;
  $("download").href=data.images.sr;
  $("download").download=(data.filename||"image").replace(/\.[^.]+$/,"")+"_x4.png";
  $("download").style.display="inline-block";
  $("preview").classList.remove("single");
  $("preview").style.display="grid"; $("empty").style.display="none";
  if(auth.user) history();
}
function setPreview(file, url, name){
  if(state.lrUrl && state.lrUrl.startsWith("blob:")) URL.revokeObjectURL(state.lrUrl);
  state.file=file; state.name=name||file.name||"image"; state.lrUrl=url;
  const im=$("img-lr");
  im.onload=()=>{
    const w=im.naturalWidth||0, h=im.naturalHeight||0;
    $("min").textContent=w+"×"+h;
    $("mout").textContent="—";
    $("mlat").textContent="—";
    $("mscale").textContent="×"+INFO.scale;
    $("meta").textContent=`${INFO.model} · ${state.name} · ${w}×${h} · 待超分`;
    $("cap-lr").textContent=w+"×"+h;
  };
  im.src=url;
  $("img-sr").removeAttribute("src");
  $("cap-sr").textContent="—";
  $("download").style.display="none";
  $("preview").classList.add("single");
  $("preview").style.display="grid";
  $("empty").style.display="none";
  $("run").disabled=false;
  err("");
}
async function history(){
  if(!auth.user){
    $("history").innerHTML='<div class="empty" style="height:120px">请先登录后查看历史记录</div>';
    $("histCount").textContent=""; return;
  }
  try{
    const r=await fetch("/api/history?limit=100");
    if(r.status===401){ auth.user=null; renderAuth(); return; }
    if(!r.ok) throw new Error("HTTP "+r.status);
    const d=await r.json(); const rows=d.items||[];
    $("histCount").textContent="共 "+rows.length+" 条记录";
    if(!rows.length){$("history").innerHTML='<div class="empty" style="height:120px">暂无记录</div>';return;}
    $("history").innerHTML=`<table><tr><th>时间</th><th>文件</th><th>输入</th><th>输出</th><th>耗时</th><th>操作</th></tr>`+
      rows.map(x=>`<tr><td>${esc((x.created_at||"").slice(0,19))}</td><td>${esc(x.filename)}</td><td class="num">${x.width}×${x.height}</td><td class="num">${x.out_width}×${x.out_height}</td><td class="num">${x.latency_ms.toFixed(1)} ms</td><td>${x.output_url?`<a class="link" href="${esc(x.output_url)}" target="_blank" rel="noopener">下载 HR</a>`:"—"}</td></tr>`).join("")+`</table>`;
  }catch(e){ $("history").innerHTML='<div class="empty" style="height:120px">历史加载失败</div>'; }
}
async function clearHistory(){
  if(!auth.user){ openAuth("login"); return; }
  if(!confirm("确定清空当前账号的全部历史记录吗？")) return;
  try{
    const r=await fetch("/api/clear",{method:"POST"});
    const d=await r.json().catch(()=>({}));
    if(!r.ok) throw new Error(d.error || ("HTTP "+r.status));
    await history();
  }catch(e){ alert("清空失败："+e.message); }
}
function previewFile(file){
  if(!file || state.busy) return;
  setPreview(file, URL.createObjectURL(file), file.name);
}
async function runSR(){
  if(!state.file || state.busy) return;
  if(!auth.user){ openAuth("login"); err("请先登录后再开始超分"); return; }
  state.busy=true; $("run").disabled=true; err("");
  try{
    const fd=new FormData(); fd.append("image",state.file,state.name);
    const r=await fetch("/api/sr",{method:"POST",body:fd});
    if(r.status===401){ auth.user=null; renderAuth(); openAuth("login"); throw new Error("登录已过期，请重新登录"); }
    if(!r.ok) throw new Error((await r.json()).error||("HTTP "+r.status));
    showResult(await r.json());
  }catch(e){err("处理失败："+e.message);}
  finally{state.busy=false;$("run").disabled=!state.file;}
}
async function sample(){
  if(state.busy) return; state.busy=true; $("run").disabled=true; err("");
  try{
    const r=await fetch("/api/sample-image");
    if(!r.ok) throw new Error((await r.json()).error||("HTTP "+r.status));
    const blob=await r.blob();
    const file=new File([blob],"sample_lr_0001.png",{type:"image/png"});
    setPreview(file, URL.createObjectURL(blob), "sample_lr_0001.png");
  }catch(e){err("示例加载失败："+e.message);}
  finally{state.busy=false;$("run").disabled=!state.file;}
}
$("drop").onclick=()=>$("file").click();
$("file").onchange=e=>{const f=e.target.files[0]; if(f) previewFile(f); e.target.value="";};
["dragenter","dragover"].forEach(ev=>$("drop").addEventListener(ev,e=>{e.preventDefault();$("drop").classList.add("drag");}));
["dragleave","drop"].forEach(ev=>$("drop").addEventListener(ev,e=>{e.preventDefault();$("drop").classList.remove("drag");}));
$("drop").addEventListener("drop",e=>{const f=e.dataTransfer.files[0]; if(f) previewFile(f);});
$("run").onclick=runSR;
$("sample").onclick=sample;
$("clear").onclick=clearHistory;
$("centerClear").onclick=clearHistory;
$("refreshBtn").onclick=history;
$("authForm").addEventListener("submit", submitAuth);
$("tabLogin").onclick=()=>openAuth("login");
$("tabRegister").onclick=()=>openAuth("register");
$("authClose").onclick=closeAuth;
$("centerClose").onclick=()=>{$("centerModal").hidden=true;};
document.querySelectorAll(".modal").forEach(m=>m.addEventListener("click",e=>{if(e.target===m) m.hidden=true;}));
document.addEventListener("keydown", e=>{ if(e.key==="Escape"){ $("authModal").hidden=true; $("centerModal").hidden=true; } });
renderInfo(); loadAuth();
</script>
</body></html>
"""


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "LSNetSR/2.1"

    def log_message(self, fmt: str, *args) -> None:
        print("%s - %s" % (self.address_string(), fmt % args))

    def _send(self, body: bytes, content_type: str, status: int = 200,
              headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, status: int = 200,
              headers: dict | None = None) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8", status, headers)

    def _session_token(self) -> str | None:
        raw = self.headers.get("Cookie", "")
        if not raw:
            return None
        cookie = SimpleCookie()
        try:
            cookie.load(raw)
        except Exception:  # noqa: BLE001
            return None
        morsel = cookie.get(SESSION_COOKIE)
        return morsel.value if morsel else None

    def _current_user(self) -> dict | None:
        return get_user_by_token(self._session_token())

    def _auth_cookie(self, token: str, max_age: int = SESSION_TTL) -> str:
        return (f"{SESSION_COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; "
                f"Max-Age={max_age}")

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 64 * 1024:
            raise ValueError("请求体为空或过大")
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("请求格式错误") from exc
        if not isinstance(data, dict):
            raise ValueError("请求格式错误")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/":
                info = dict(MODEL_META)
                info["model"] = MODEL_NAME
                info["scale"] = SCALE
                html = INDEX_HTML.replace("__INFO__", json.dumps(info, ensure_ascii=False))
                self._send(html.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/info":
                info = dict(MODEL_META)
                info["model"] = MODEL_NAME
                info["scale"] = SCALE
                self._json(info)
            elif path == "/api/me":
                user = self._current_user()
                if user is None:
                    self._json({"error": "未登录"}, 401)
                else:
                    self._json({"user": user, "history_count": get_history_count(user["id"])})
            elif path == "/api/history":
                user = self._current_user()
                if user is None:
                    self._json({"error": "请先登录"}, 401)
                    return
                try:
                    limit = int(parse_qs(parsed.query).get("limit", ["50"])[0])
                except (TypeError, ValueError):
                    limit = 50
                self._json({"items": get_history(user["id"], limit)})
            elif path == "/api/sample-image":
                sample_path = ROOT / "datasets" / "samples" / "lr_0001.png"
                self._send(sample_path.read_bytes(), "image/png")
            elif path == "/api/sample":
                user = self._current_user()
                if user is None:
                    self._json({"error": "请先登录"}, 401)
                    return
                sample_path = ROOT / "datasets" / "samples" / "lr_0001.png"
                with Image.open(sample_path) as im:
                    img = im.convert("RGB")
                result = run_once(self.server.store, img, "sample_lr_0001.png", save=False)
                self._json(result)
            elif path == "/api/health":
                self._json({"ok": True, "device": str(self.server.store.device)})
            elif path.startswith("/outputs/"):
                user = self._current_user()
                if user is None:
                    self._json({"error": "请先登录"}, 401)
                    return
                name = Path(path).name
                if not name or not user_owns_output(user["id"], name):
                    self._json({"error": "not found"}, 404)
                    return
                file_path = OUTPUT_DIR / name
                if not file_path.is_file():
                    self._json({"error": "not found"}, 404)
                    return
                self._send(file_path.read_bytes(), "image/png")
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/register":
                try:
                    data = self._read_json()
                except ValueError as exc:
                    self._json({"error": str(exc)}, 400)
                    return
                username = data.get("username")
                password = data.get("password")
                if not isinstance(username, str) or not isinstance(password, str):
                    self._json({"error": "用户名和密码格式不正确"}, 400)
                    return
                username = username.strip()
                if not USERNAME_RE.fullmatch(username):
                    self._json({"error": "用户名需为 3–24 位中文、字母、数字或下划线"}, 400)
                    return
                if not (6 <= len(password) <= 64):
                    self._json({"error": "密码长度需为 6–64 位"}, 400)
                    return
                try:
                    user = create_user(username, password)
                except ValueError as exc:
                    self._json({"error": str(exc)}, 409)
                    return
                token = create_session(user["id"])
                self._json({"ok": True, "user": user},
                           headers={"Set-Cookie": self._auth_cookie(token)})
                return

            if path == "/api/login":
                try:
                    data = self._read_json()
                except ValueError as exc:
                    self._json({"error": str(exc)}, 400)
                    return
                username = data.get("username")
                password = data.get("password")
                if not isinstance(username, str) or not isinstance(password, str):
                    self._json({"error": "用户名和密码格式不正确"}, 400)
                    return
                user = authenticate_user(username.strip(), password)
                if user is None:
                    self._json({"error": "用户名或密码错误"}, 401)
                    return
                token = create_session(user["id"])
                self._json({"ok": True, "user": user},
                           headers={"Set-Cookie": self._auth_cookie(token)})
                return

            if path == "/api/logout":
                delete_session(self._session_token())
                self._json({"ok": True}, headers={"Set-Cookie": self._auth_cookie("", 0)})
                return

            if path == "/api/clear":
                user = self._current_user()
                if user is None:
                    self._json({"error": "请先登录"}, 401)
                    return
                deleted = forget_history(user["id"])
                self._json({"ok": True, "deleted": deleted})
                return

            if path != "/api/sr":
                self._json({"error": "not found"}, 404)
                return

            user = self._current_user()
            if user is None:
                self._json({"error": "请先登录"}, 401)
                return

            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 30 * 1024 * 1024:
                self._json({"error": "invalid or too large upload (max 30 MB)"}, 413)
                return
            ctype = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in ctype:
                self._json({"error": "multipart/form-data required"}, 400)
                return
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={"REQUEST_METHOD": "POST", "CONTENT_TYPE": ctype},
            )
            if "image" not in form:
                self._json({"error": "missing image"}, 400)
                return
            item = form["image"]
            raw = item.file.read()
            try:
                img = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"cannot decode image: {exc}"}, 400)
                return
            try:
                result = run_once(self.server.store, img, item.filename or "upload.png")
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
                return
            add_history({
                "user_id": user["id"],
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model": MODEL_NAME,
                "filename": item.filename or "upload.png",
                "width": result["input"]["width"],
                "height": result["input"]["height"],
                "out_width": result["output"]["width"],
                "out_height": result["output"]["height"],
                "latency_ms": result["latency_ms"],
                "output_path": result["output_path"],
            })
            self._json(result)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    init_db()
    device = torch.device(args.device)
    store = ModelStore(device)
    store.warmup()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.store = store
    print(f"LSNet SR app: http://{args.host}:{args.port}/  device={device}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("bye")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
