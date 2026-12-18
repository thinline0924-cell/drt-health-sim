"""手元のパソコンだけで動く小さなサーバー。127.0.0.1 にだけつなぐ。"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from . import data as D
from .runner import RUNNER

STATIC = Path(__file__).resolve().parent / "static"


class Handler(BaseHTTPRequestHandler):
    server_version = "drtsim"

    def log_message(self, fmt, *args):   # 画面の操作ごとに黒い窓へ書かない
        pass

    # ---------------------------------------------------------------- 返す
    def _send(self, body: bytes, ctype: str, status: int = 200, extra: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200):
        self._send(json.dumps(obj, ensure_ascii=False, allow_nan=False, default=str).encode("utf-8"),
                   "application/json; charset=utf-8", status)

    # ---------------------------------------------------------------- GET
    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self._static("index.html")
            if u.path.startswith("/static/"):
                return self._static(u.path[len("/static/"):])
            if u.path == "/api/folders":
                return self._json(D.folders())
            if u.path == "/api/results":
                return self._json(D.results(D.folder_path(q.get("folder"))))
            if u.path == "/api/realistic":
                return self._json(D.realistic())
            if u.path == "/api/progress":
                return self._json(D.progress(D.folder_path(q.get("folder"))))
            if u.path == "/api/town":
                return self._json(D.town(D.folder_path(q.get("folder"))))
            if u.path == "/api/sensitivity":
                return self._json(D.sensitivity(D.folder_path(q.get("folder"))))
            if u.path == "/api/params":
                return self._json(D.params())
            if u.path == "/api/job":
                return self._json(RUNNER.status())
            if u.path == "/api/figures":
                return self._json(D.figure_list(D.folder_path(q.get("folder"))))
            if u.path == "/api/figure":
                key, size, fmt = q.get("key", ""), q.get("size", "slide_full"), q.get("fmt", "png")
                body = D.figure(D.folder_path(q.get("folder")), key, size, fmt)
                extra = {}
                if q.get("download"):
                    extra["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(f'{key}_{size}.{fmt}')}"
                return self._send(body, D.FORMATS[fmt], extra=extra)
            self._json({"error": "見つかりません"}, 404)
        except ValueError as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({"error": f"うまく動きませんでした：{e}"}, 500)

    # ---------------------------------------------------------------- POST
    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/open-folder":
                p = D.folder_path(q.get("folder"))
                if os.name == "nt":
                    os.startfile(p)  # type: ignore[attr-defined]  # エクスプローラーで開く
                return self._json({"ok": True, "path": str(p)})
            if u.path == "/api/job/start":
                n = int(self.headers.get("Content-Length") or 0)
                b = json.loads(self.rfile.read(n) or b"{}") if n else {}
                folder = D.folder_path(b["folder"]).name if b.get("folder") else ""
                return self._json(RUNNER.start(str(b.get("what", "")), parts=str(b.get("parts", "all")),
                                               method=str(b.get("method", "tabu")), jobs=int(b.get("jobs", 2)),
                                               new=bool(b.get("new")),
                                               folder=str(D.OUTPUTS / folder) if folder else ""))
            if u.path == "/api/job/stop":
                return self._json(RUNNER.stop())
            self._json({"error": "見つかりません"}, 404)
        except ValueError as e:
            self._json({"error": str(e)}, 400)

    def _static(self, rel: str):
        p = (STATIC / rel).resolve()
        if STATIC.resolve() not in p.parents or not p.is_file():
            return self._json({"error": "見つかりません"}, 404)
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        self._send(p.read_bytes(), ctype)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m drtsim.app", description="DRT健康シミュレーターの画面を開く")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="ブラウザを開かない")
    a = ap.parse_args(argv)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"画面：{url}\nこの黒い窓を閉じると終わります。")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
