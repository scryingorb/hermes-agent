"""Extra review checks. Run with the test interpreter from the patched source root.

Uses synthetic values only. This is independent evidence, outside the submitted diff.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
MODEL = "fixture-182035"
WINDOWS = {"dummy-left": 131072, "dummy-right": 65536}


class IPv6Only(ThreadingHTTPServer):
    address_family = socket.AF_INET6
    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        super().server_bind()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, data, location=None):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if location:
            self.send_header("Location", location)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        token = self.headers.get("Authorization", "").removeprefix("Bearer ")
        self.server.seen.append((self.command, self.path, self.headers["Host"], token, self.headers.get("X-Route")))
        if getattr(self.server, "down", False):
            if self.command == "POST":
                self.rfile.read(int(self.headers["Content-Length"]))
            return self.send(503, {})
        if self.path == "/same":
            return self.send(302, {}, "/switch")
        if self.path == "/switch":
            return self.send(302, {}, f"http://127.0.0.1:{self.server.server_port}/finish")
        if self.path == "/finish":
            return self.send(200, {})
        if self.path == "/reject" or token not in WINDOWS:
            return self.send(401, {})
        if self.path == "/edge/api/tags":
            return self.send(200, {"models": [{"name": MODEL}]})
        if self.path == "/edge/v1/models":
            return self.send(200, {"data": [{"id": MODEL}]})
        if self.path == "/edge/api/ps":
            return self.send(200, {"models": [{"name": MODEL + ":latest", "context_length": 32768}]})
        if self.path == "/edge/api/show" and self.command == "POST":
            if json.loads(self.rfile.read(int(self.headers["Content-Length"])))["name"] != MODEL:
                return self.send(400, {})
            return self.send(200, {"parameters": f"num_ctx {WINDOWS[token]}",
                              "model_info": {"llama.context_length": 262144}, "capabilities": ["vision"]})
        if self.path == "/cpp/v1/models":
            return self.send(200, {"data": [{"id": MODEL, "owned_by": "llamacpp", "context_length": 262144}]})
        if self.path == "/cpp/v1/props":
            return self.send(200, {"default_generation_settings": {"n_ctx": 49152}, "model_alias": MODEL})
        return self.send(404, {})

    do_POST = do_GET


@contextmanager
def serve(cls, host, port=0):
    with cls((host, port), Handler) as server:
        server.seen = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(5)
            assert not thread.is_alive()


def check_offline(url):
    from agent import model_metadata as mm, model_metadata_http as http
    # Idle offline() deliberately avoids looking up profile credentials, including local disk rows.
    with http.offline():
        for key in (*WINDOWS, "", "dummy-third"):
            assert mm.get_cached_context_length(MODEL, url, api_key=key) is None
            assert mm.get_model_context_length(MODEL, url, api_key=key, provider="custom") == 256000
    print("PASS idle mode ignores local credential rows", flush=True)


def check_outage(url):
    from agent import model_metadata as mm
    for key, expected in reversed(list(WINDOWS.items())):
        assert mm.get_cached_context_length(MODEL, url, api_key=key) == expected
        assert mm.get_model_context_length(MODEL, url, api_key=key, provider="custom") == expected
        for literal in ("127.0.0.1", "[::1]"):
            assert mm.get_cached_context_length(MODEL, url.replace("localhost", literal), api_key=key) is None
    for key in ("", "dummy-third"):
        assert mm.get_cached_context_length(MODEL, url, api_key=key) is None
        assert mm.get_model_context_length(MODEL, url, api_key=key, provider="custom") == 256000
    print("PASS fresh process, reverse read on 503, two warm credentials, cold third, keyless, literal cache misses", flush=True)


def check_live():
    from agent import model_metadata as mm, model_metadata_http as http
    from agent.ollama_served_context import query_ollama_served_context
    with serve(IPv6Only, "::1") as v6:
        port = v6.server_port
        authority = f"localhost:{port}"
        base = f"http://{authority}"
        url = base + "/edge/v1"
        # Keep the other side of this port unavailable during the IPv6-only checks.
        with socket.socket(socket.AF_INET) as held:
            held.bind(("127.0.0.1", port))
            key = "dummy-left"
            assert mm.get_model_context_length(MODEL, url, api_key=key, provider="custom", config_context_length=98765) == 98765
            assert not v6.seen
            for k, expected in WINDOWS.items():
                actual = mm.get_model_context_length(MODEL, url, api_key=k, provider="custom")
                assert actual == expected, (actual, expected)
                assert mm.get_cached_context_length(MODEL, url, api_key=k) == expected
            assert mm.detect_local_server_type(url, key) == "ollama"
            assert mm.query_ollama_num_ctx(MODEL, url, key) == 131072
            assert mm._query_ollama_api_show(MODEL, url, key) == 262144
            assert mm.query_ollama_supports_vision(MODEL, url, key) is True
            assert query_ollama_served_context(MODEL, url, key) == 32768
            assert mm.fetch_endpoint_model_metadata(base + "/cpp/v1", key)[MODEL]["context_length"] == 49152
            assert all(host == authority and k in WINDOWS for _, _, host, k, _ in v6.seen)
            paths = {p for _, p, *_ in v6.seen}
            assert {"/edge/v1/models", "/edge/api/tags", "/edge/api/ps", "/edge/api/show", "/cpp/v1/props"} <= paths
            for path in (mm._get_context_cache_path(), mm._local_probe_disk_cache_path()):
                content = path.read_text(encoding="utf-8")
                assert all(k not in content for k in WINDOWS)
            print("PASS actual IPv6-only authenticated HTTP, prefix, Host, configured override, Ollama, llama.cpp and cache files", flush=True)
            count = len(v6.seen)
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--offline", url], check=True, timeout=65)
            assert len(v6.seen) == count
            print("PASS offline child made no server requests", flush=True)
            v6.down = True
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--outage", url], check=True, timeout=65)
            assert set(WINDOWS) <= {row[3] for row in v6.seen[count:]}
            v6.down = False
            count = len(v6.seen)
        # Same port, two different loopback servers. HTTP responses must not switch family.
        with serve(ThreadingHTTPServer, "127.0.0.1", port) as v4:
            h = {"Authorization": "Bearer dummy-left", "X-Route": "private-route"}
            assert http.get(base + "/reject", headers=h).status_code == 401
            assert len(v4.seen) == 1 and len(v6.seen) == count
            assert v4.seen[0][2:] == (authority, key, "private-route")
            assert http.get(base + "/same", headers=h).status_code == 200
            assert [r[1] for r in v4.seen] == ["/reject", "/same", "/switch", "/finish"]
            assert v4.seen[-2][2:] == (authority, key, "private-route")
            assert v4.seen[-1][2:] == (f"127.0.0.1:{port}", "", None)
            assert len(v6.seen) == count
            print("PASS IPv4 preferred, no family retry on 401, credentials retained on same-origin redirect and dropped on literal redirect", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    if sys.argv[1:2] == ["--offline"]:
        check_offline(sys.argv[2])
    elif sys.argv[1:2] == ["--outage"]:
        check_outage(sys.argv[2])
    else:
        with tempfile.TemporaryDirectory(prefix="review-182035-") as work:
            os.environ.update(HERMES_HOME=work, HERMES_RUNTIME_DIR=str(Path(work) / "runtime"),
                              HERMES_DISABLE_LAZY_INSTALLS="1", NO_PROXY="*", no_proxy="*")
            check_live()
