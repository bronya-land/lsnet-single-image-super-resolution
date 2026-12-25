"""End-to-end API test for the LR → HR web app (standard library only).

Start the app first:
    .venv\\Scripts\\python.exe app.py --port 8000
Then:
    .venv\\Scripts\\python.exe tools\\test_api.py

Tests use throwaway accounts in the local SQLite database.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from http.cookiejar import CookieJar
from pathlib import Path

BASE = os.environ.get("LSNET_BASE", "http://127.0.0.1:8000")
ROOT = Path(__file__).resolve().parents[1]
LR = ROOT / "datasets" / "samples" / "lr_0001.png"


class Client:
    def __init__(self) -> None:
        self.jar = CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))

    def get_json(self, path: str) -> tuple[int, dict]:
        return self._json(urllib.request.Request(BASE + path))

    def get_bytes(self, path: str) -> tuple[int, bytes]:
        req = urllib.request.Request(BASE + path)
        try:
            with self.opener.open(req, timeout=120) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            BASE + path,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        return self._json(req)

    def post_multipart(self, path: str, filename: str, raw: bytes) -> tuple[int, dict]:
        boundary = "----LSNet" + uuid.uuid4().hex
        body = bytearray()
        body += f"--{boundary}\r\n".encode()
        body += f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'.encode()
        body += b"Content-Type: application/octet-stream\r\n\r\n"
        body += raw + b"\r\n"
        body += f"--{boundary}--\r\n".encode()
        req = urllib.request.Request(BASE + path, data=bytes(body), method="POST")
        req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
        req.add_header("Content-Length", str(len(body)))
        return self._json(req, timeout=180)

    def _json(self, req: urllib.request.Request, timeout: int = 120) -> tuple[int, dict]:
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                return exc.code, json.loads(body)
            except json.JSONDecodeError:
                return exc.code, {"raw": body}


def main() -> None:
    checks: list[tuple[str, bool, str]] = []
    suffix = uuid.uuid4().hex[:8]
    user_a = "test_" + suffix
    user_b = "testb_" + suffix
    password = "Passw0rd!"
    anon = Client()
    client_a = Client()
    client_b = Client()

    status, health = anon.get_json("/api/health")
    checks.append(("T01 健康检查", status == 200 and health.get("ok") is True, str(health)))

    status, info = anon.get_json("/api/info")
    checks.append(("T02 模型信息", status == 200 and info.get("model") == "LSNet-B", str(info)))

    status, raw = anon.get_bytes("/api/sample-image")
    checks.append(("T03 示例原图公开", status == 200 and raw.startswith(b"\x89PNG"), f"{len(raw)} bytes"))

    status, page = anon.get_bytes("/")
    html = page.decode("utf-8", errors="replace")
    ok = status == 200 and all(
        k in html for k in ("待超分", "previewFile", "runSR", "preview.single",
                            "个人中心", "authModal", "loadAuth")
    )
    checks.append(("T04 两段式页面+个人中心", ok, "preview/runSR/authModal/profile"))

    status, data = anon.get_json("/api/history")
    checks.append(("T05 未登录历史 401", status == 401, str(data)))

    status, data = anon.get_json("/api/sample")
    checks.append(("T06 未登录示例推理 401", status == 401, str(data)))

    status, reg = anon.post_json("/api/register", {"username": user_a, "password": password})
    checks.append(("T07 注册并自动登录", status == 200 and reg.get("user", {}).get("username") == user_a, str(reg)))

    status, me = anon.get_json("/api/me")
    checks.append(("T08 个人资料", status == 200 and me.get("user", {}).get("username") == user_a, str(me)))

    status, sample = anon.get_json("/api/sample")
    ok = (
        status == 200
        and sample["input"]["width"] * 4 == sample["output"]["width"]
        and sample["input"]["height"] * 4 == sample["output"]["height"]
        and sample["images"]["lr"].startswith("data:image/png;base64,")
        and sample["images"]["sr"].startswith("data:image/png;base64,")
    )
    checks.append(("T09 登录后示例 LR→HR", ok, f"{sample.get('input')} -> {sample.get('output')}, {sample.get('latency_ms')} ms"))

    status, result = anon.post_multipart("/api/sr", "lr_0001.png", LR.read_bytes())
    ok = (
        status == 200
        and result["input"]["width"] * 4 == result["output"]["width"]
        and result["input"]["height"] * 4 == result["output"]["height"]
        and result["images"]["sr"].startswith("data:image/png;base64,")
        and result["output_url"].startswith("/outputs/")
    )
    checks.append(("T10 登录后上传推理", ok, f"{result.get('input')} -> {result.get('output')}, {result.get('latency_ms')} ms"))

    status, hist = anon.get_json("/api/history")
    items = hist.get("items", [])
    ok = status == 200 and len(items) >= 1 and items[0]["out_width"] == items[0]["width"] * 4
    checks.append(("T11 个人历史入库", ok, f"{len(items)} 条，首条 {items[0].get('filename') if items else None}"))

    if result.get("output_url"):
        status, out = anon.get_bytes(result["output_url"])
        checks.append(("T12 本人下载 HR", status == 200 and out.startswith(b"\x89PNG"), f"{len(out)} bytes"))
    else:
        status, out = 0, b""
        checks.append(("T12 本人下载 HR", False, "missing output_url"))

    status, reg_b = client_b.post_json("/api/register", {"username": user_b, "password": password})
    checks.append(("T13 第二用户注册", status == 200 and reg_b.get("user", {}).get("username") == user_b, str(reg_b)))

    status, hist_b = client_b.get_json("/api/history")
    checks.append(("T14 历史隔离", status == 200 and hist_b.get("items") == [], f"{len(hist_b.get('items', []))} 条"))

    other_status = 0
    if result.get("output_url"):
        other_status, _ = client_b.get_bytes(result["output_url"])
    checks.append(("T15 输出越权 404", other_status == 404, f"status={other_status}"))

    status, logout = anon.post_json("/api/logout", {})
    checks.append(("T16 退出登录", status == 200 and logout.get("ok") is True, str(logout)))

    status, data = anon.get_json("/api/history")
    checks.append(("T17 退出后历史 401", status == 401, str(data)))

    status, data = anon.post_json("/api/register", {"username": user_a, "password": password})
    checks.append(("T18 重名注册 409", status == 409, str(data)))

    status, data = anon.post_json("/api/login", {"username": user_a, "password": "WrongPass!"})
    checks.append(("T19 错误密码 401", status == 401, str(data)))

    status, login = anon.post_json("/api/login", {"username": user_a, "password": password})
    checks.append(("T20 正确登录", status == 200 and login.get("user", {}).get("username") == user_a, str(login)))

    status, bad = anon.post_multipart("/api/sr", "bad.png", b"not an image")
    checks.append(("T21 非法图片 400", status == 400, str(bad)))

    status, clear = anon.post_json("/api/clear", {})
    checks.append(("T22 清空本人历史", status == 200 and clear.get("ok") is True, str(clear)))

    status, hist = anon.get_json("/api/history")
    checks.append(("T23 清空后历史为空", status == 200 and hist.get("items") == [], f"{len(hist.get('items', []))} 条"))

    status, bad = anon.get_json("/api/no-such")
    checks.append(("T24 未知路由 404", status == 404, str(bad)))

    failed = 0
    for name, ok, detail in checks:
        print(("PASS " if ok else "FAIL ") + name + " | " + detail)
        failed += 0 if ok else 1
    print(f"\n{len(checks) - failed}/{len(checks)} passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
