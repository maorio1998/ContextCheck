#!/usr/bin/env python3
"""Context Check local UI and JSON API. Run with Python 3.9 or newer."""

import argparse
import json
import os
from pathlib import Path
from socketserver import TCPServer
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from cc.core import Engine, cases, encode, number, providers, suite, version

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}


class LoopbackServer(ThreadingHTTPServer):
    """Bind without reverse DNS. Some offline systems spend seconds in getfqdn()."""

    def server_bind(self):
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class Handler(BaseHTTPRequestHandler):
    server_version = "ContextCheck/1"

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def send(self, data, status=200, mime="application/json"):
        if not isinstance(data, bytes):
            data = encode(data).encode("utf8", "replace")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "base-uri 'none'; object-src 'none'; frame-ancestors 'none'; form-action 'self'",
        )
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        host = self.headers.get("Host", "")
        port = self.server.server_port
        return (
            host in (f"127.0.0.1:{port}", f"localhost:{port}")
            and self.headers.get("Origin") in (None, "http://" + host)
            and self.headers.get("Sec-Fetch-Site") not in ("cross-site", "same-site")
        )

    def dispatch(self):
        if not self.allowed():
            return self.send({"error": "只能通过本机地址访问"}, 403)
        db = self.server.engine
        parsed = urlsplit(self.path)
        path = parsed.path
        if self.command == "GET":
            if path in ASSETS:
                filename, mime = ASSETS[path]
                return self.send((ROOT / "web" / filename).read_bytes(), mime=mime)
            params = {k: v[0] for k, v in parse_qs(parsed.query).items()}
            if path == "/api/state":
                return self.send(db.state())
            if path == "/api/run":
                return self.send(db.detail(number(params.get("id"), 1, 2**53)))
            if path == "/api/paper":
                profile = params.get("profile", "complete")
                seed = number(params.get("seed", 42), 0, 9999999)
                group = cases(profile, seed)
                return self.send(
                    dict(
                        profile=profile,
                        seed=seed,
                        version=version(profile),
                        questions=[
                            {
                                key: c[key]
                                for key in ("id", "title", "category", "max_tokens", "messages")
                            }
                            for c in group
                        ],
                    )
                )
            if path == "/api/cases":
                group = cases(params.get("profile", "complete"), number(params.get("seed", 42), 0, 9999999))
                return self.send(group)
        else:
            if (
                self.headers.get("X-Context-Check") != "1"
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send({"error": "请从本地控制台提交"}, 403)
            size = number(
                self.headers.get("Content-Length"), 2, 200000 if path == "/api/grade" else 16384
            )
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("请求体格式不正确")
            if path == "/api/grade":
                profile = data.get("profile")
                text = data.get("answer")
                if not isinstance(profile, str) or not isinstance(text, str) or not text.strip():
                    raise ValueError("请粘贴有效回答")
                group = cases(profile, number(data.get("seed"), 0, 9999999))
                case = next((q for q in group if q["id"] == data.get("id")), None)
                if not case or data.get("version") != version(profile):
                    raise ValueError("请重新生成试卷，题目或版本不匹配")
                return self.send(dict(suite.grade(case, text), expected=case["expected"]))
            if path == "/api/save":
                return self.send(db.save(data))
            if path == "/api/run":
                return self.send({"ids": db.enqueue(data.get("ids"), data.get("profile", "quick"))})
            if path == "/api/cancel":
                return self.send(db.cancel(number(data.get("id"), 1, 2**53)))
            if path in ("/api/schedule", "/api/reset", "/api/archive"):
                return self.send(
                    db.update(
                        number(data.get("id"), 1, 2**53),
                        path[5:],
                        data.get("interval", 0),
                        data.get("profile", "monitor"),
                    )
                )
        self.send({"error": "找不到页面"}, 404)

    def do_GET(self):
        try:
            self.dispatch()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (UnicodeError, json.JSONDecodeError, TypeError, OverflowError, RecursionError):
            self.send({"error": "输入格式不正确"}, 400)
        except (ValueError, providers.ProviderError) as exc:
            self.send({"error": str(exc)}, 400)
        except Exception:
            self.send({"error": "本地服务内部异常，请检查数据目录和程序版本"}, 500)

    do_POST = do_GET


def acquire(folder):
    folder.mkdir(parents=True, exist_ok=True)
    handle = (folder / ".lock").open("a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except OSError:
        handle.close()
        raise SystemExit("该目录已被其他 Context Check 实例占用。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8721)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--open", action="store_true", help="open the local dashboard")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        server = LoopbackServer(("127.0.0.1", args.port), Handler)
    except OSError:
        raise SystemExit(f"端口 {args.port} 已占用。请打开已有实例，或使用 --port 指定其他端口。")
    with server, acquire(args.data_dir):
        server.engine = Engine(args.data_dir)
        server.engine.start()
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Context Check   {url}   Ctrl+C to stop", flush=True)
        if args.open:
            threading.Timer(0.4, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.engine.close()


if __name__ == "__main__":
    main()
