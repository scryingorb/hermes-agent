"""Transparent timing of real, local TCP connects during a server-detection request.
Run from the target checkout with the repository's Python test interpreter.
"""
import json
import os
import socket
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path.cwd()))


class V6(ThreadingHTTPServer):
    address_family = socket.AF_INET6

    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        super().server_bind()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.hits.append((self.path, self.headers["Host"].rsplit(":", 1)[0]))
        ok = self.path == "/version"
        body = b'{"version":"test"}' if ok else b'{}'
        self.send_response(200 if ok else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def trial(ipv6):
    cls, bind = (V6, "::1") if ipv6 else (ThreadingHTTPServer, "127.0.0.1")
    with cls((bind, 0), Handler) as server, socket.socket(socket.AF_INET if ipv6 else socket.AF_INET6) as other:
        if not ipv6:
            other.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        other.bind(("127.0.0.1" if ipv6 else "::1", server.server_port))
        server.hits = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        calls = []
        dial = socket.create_connection

        def observe(address, timeout=None, *args, **kwargs):
            started = time.perf_counter()
            item = {"host": address[0], "timeout": round(timeout, 3), "result": "connected"}
            calls.append(item)
            try:
                return dial(address, timeout, *args, **kwargs)
            except OSError as exc:
                item["result"] = type(exc).__name__
                raise
            finally:
                item["seconds"] = round(time.perf_counter() - started, 4)

        try:
            # Record the real socket operation without changing its inputs or outcome.
            with patch.object(socket, "create_connection", observe):
                result = mm.detect_local_server_type(f"http://localhost:{server.server_port}/v1")
            row = {"listener":bind, "detection":result, "connections":calls, "http":server.hits}
            print(json.dumps(row), flush=True)
            if "--expect-fixed" in sys.argv:
                assert result == "vllm" and len(server.hits) == 5
                assert all(host == "localhost" for path, host in server.hits)
                assert calls[0]["host"] == "127.0.0.1"
                assert [c["host"] for c in calls if c["result"] == "connected"] == [bind] * 5
                assert len(calls) == 5 + int(ipv6)
        finally:
            server.shutdown()
            thread.join(5)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    with tempfile.TemporaryDirectory(prefix="connect-182035-") as home:
        os.environ.update(HERMES_HOME=home, HERMES_RUNTIME_DIR=str(Path(home) / "runtime"),
                          HERMES_DISABLE_LAZY_INSTALLS="1", NO_PROXY="*", no_proxy="*")
        from agent import model_metadata as mm
        for i in range(3):
            trial(True)
            trial(False)
