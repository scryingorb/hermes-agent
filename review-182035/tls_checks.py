"""Verify the loopback transport with ephemeral certificates and an isolated real provider config."""
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import os
import socket
import ssl
import sys
import tempfile
import threading

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from truststore._ssl_constants import _original_SSLContext
import httpx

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
        self.server.hits.append((self.path, self.headers.get("Host"), self.headers.get("Authorization"),
                                 self.headers.get("X-Route")))
        body = json.dumps({"models": [{"key": "tls-fixture", "loaded_instances": [
                          {"config": {"context_length": 65536}}]}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def server(folder, dnsname, cls, address):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, dnsname)])
    now = datetime.now(UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(dnsname)]), critical=False)
            .sign(key, hashes.SHA256()))
    certificate = folder / (dnsname + ".pem")
    certificate.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    pk = folder / (dnsname + ".key")
    pk.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption()))
    context = _original_SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, pk)
    with cls(address, Handler) as s:
        s.sni, s.hits = [], []
        context.set_servername_callback(lambda sock, name, ctxt: s.sni.append(name))
        s.socket = context.wrap_socket(s.socket, server_side=True)
        thread = threading.Thread(target=s.serve_forever, daemon=True)
        thread.start()
        try:
            yield s, certificate
        finally:
            s.shutdown()
            thread.join(5)


def check():
    from agent import model_metadata as mm, model_metadata_http as http
    from hermes_cli.config import save_config, get_custom_provider_tls_settings
    with server(folder, "localhost", V6, ("::1", 0)) as (v6, trusted):
        port = v6.server_port
        url = f"https://localhost:{port}/edge/v1"
        with socket.socket(socket.AF_INET) as closed:
            closed.bind(("127.0.0.1", port))
            save_config({"custom_providers": [{"name": "local-test", "base_url": url,
                        "ssl_ca_cert": str(trusted), "extra_headers": {"X-Route": "fixture"}}]})
            assert get_custom_provider_tls_settings(url).get("ssl_ca_cert") == str(trusted)
            assert mm.detect_local_server_type(url, "dummy") == "lm-studio"
            assert mm.get_model_context_length("tls-fixture", url, api_key="dummy", provider="custom") == 65536
            assert len(v6.hits) >= 2
            assert all(row == ("/edge/api/v1/models", f"localhost:{port}", "Bearer dummy", "fixture")
                       for row in v6.hits), v6.hits
            assert v6.sni and set(v6.sni) == {"localhost"}
            print("PASS IPv6-only TLS, localhost SNI, Host, prefix, saved CA, configured X-Route, bearer, 65536", flush=True)
            ssl_ctx = http.resolve_verify(url)
            assert ssl_ctx.check_hostname and ssl_ctx.verify_mode == ssl.CERT_REQUIRED
            try:
                http.get(url.replace("localhost", "[::1]") + "/models", verify=ssl_ctx, timeout=3)
            except httpx.ConnectError as exc:
                assert "CERTIFICATE_VERIFY_FAILED" in str(exc)
            else:
                raise AssertionError("accepted the wrong SAN")
            print("PASS explicit IPv6 address rejected by DNS-only certificate", flush=True)
        # Two servers on one port. Trust both certificates. The IPv4 name mismatch must
        # end the request without sending anything to the healthy IPv6 service.
        with server(folder, "wrong.invalid", ThreadingHTTPServer, ("127.0.0.1", port)) as (v4, other):
            ctx = _original_SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.load_verify_locations(cafile=str(other))
            ctx.load_verify_locations(cafile=str(trusted))
            before = len(v6.sni)
            try:
                http.get(url + "/models", verify=ctx, timeout=3)
            except httpx.ConnectError as exc:
                assert "CERTIFICATE_VERIFY_FAILED" in str(exc)
            else:
                raise AssertionError("unexpected TLS success")
            assert v4.sni == ["localhost"] and not v4.hits and len(v6.sni) == before
            print("PASS no second TLS handshake or fallback to the healthy sibling on certificate failure", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    with tempfile.TemporaryDirectory(prefix="tls-182035-") as tmp:
        folder = Path(tmp)
        os.environ.update(HERMES_HOME=tmp, HERMES_RUNTIME_DIR=str(folder / "runtime"),
                          HERMES_DISABLE_LAZY_INSTALLS="1", NO_PROXY="*", no_proxy="*")
        check()
