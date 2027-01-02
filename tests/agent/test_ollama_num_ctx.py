"""Tests for Ollama num_ctx context length detection and injection.

Covers:
  agent/model_metadata.py — query_ollama_num_ctx()
  run_agent.py — _ollama_num_ctx detection + extra_body injection
"""

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import model_metadata
from agent.agent_init_ollama import _configure_ollama_num_ctx
from agent.model_metadata import query_ollama_num_ctx, query_ollama_supports_vision
from agent.transports.chat_completions import ChatCompletionsTransport
from hermes_cli.config import save_config
from providers import get_provider_profile


# ═══════════════════════════════════════════════════════════════════════
# Level 1: query_ollama_num_ctx — Ollama API interaction
# ═══════════════════════════════════════════════════════════════════════


def _mock_httpx_client(show_response_data, status_code=200):
    """Create a mock httpx.Client context manager that returns given /api/show data."""
    mock_resp = MagicMock(status_code=status_code)
    mock_resp.json.return_value = show_response_data
    mock_client = MagicMock()
    mock_client.post.return_value = mock_resp
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_client)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    return mock_ctx, mock_client


class TestQueryOllamaNumCtx:
    """Test the Ollama /api/show context length query."""

    def test_returns_context_from_model_info(self):
        """Should extract context_length from GGUF model_info metadata."""
        show_data = {
            "model_info": {"llama.context_length": 131072},
            "parameters": "",
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            # httpx is imported inside the function — patch the module import
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("llama3.1:8b", "http://localhost:11434/v1")

        assert result == 131072

    def test_prefers_explicit_num_ctx_from_modelfile(self):
        """If the Modelfile sets num_ctx explicitly, that should take priority."""
        show_data = {
            "model_info": {"llama.context_length": 131072},
            "parameters": "num_ctx 32768\ntemperature 0.7",
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("custom-model", "http://localhost:11434")

        assert result == 32768




    def test_strips_provider_prefix(self):
        """Should strip 'local:' prefix from model name before querying."""
        show_data = {
            "model_info": {"qwen2.context_length": 32768},
            "parameters": "",
        }
        mock_ctx, mock_client = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("local:qwen2.5:7b", "http://localhost:11434/v1")

        # Verify the post was called with stripped name (no "local:" prefix)
        call_args = mock_client.post.call_args
        assert call_args.kwargs["json"]["name"] == "qwen2.5:7b"
        assert result == 32768


@pytest.fixture
def ollama_gateway():
    """One model and GGUF maximum, different Modelfile settings per route (#182121)."""
    shows = []
    windows = {"route-large": 131_072, "route-small": 65_536}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            if self.path == "/api/tags":
                return self.reply(200, {"models": [{"name": "fixture:latest"}]})
            self.reply(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/api/show" or body.get("name") != "fixture:latest":
                return self.reply(404, {})
            route = self.headers.get("X-Route") or self.headers.get("Authorization", "").removeprefix("Bearer ")
            if route == "no-key-required":
                route = ""
            shows.append(route)
            if route not in windows:
                return self.reply(503, {})
            self.reply(200, {"parameters": f"num_ctx {windows[route]}", "model_info": {"llama.context_length": 262_144}})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", shows, windows
        finally:
            server.shutdown()
            thread.join()


def _startup_options(url, key, *, override=None, cap=None):
    agent = SimpleNamespace(model="fixture:latest", base_url=url, api_key=key, provider="custom", quiet_mode=True)
    _configure_ollama_num_ctx(agent, {"ollama_num_ctx": override}, cap)
    kwargs = ChatCompletionsTransport().build_kwargs(
        model=agent.model, messages=[{"role": "user", "content": "Hi"}], base_url=url,
        provider_profile=get_provider_profile("custom"), ollama_num_ctx=agent._ollama_num_ctx,
    )
    return agent._ollama_num_ctx, kwargs["extra_body"]["options"]["num_ctx"]


def _query_in_child(url, *keys):
    """A new interpreter shares only the test profile's disk cache with the parent."""
    probe = """
import json
import sys
from agent.model_metadata import query_ollama_num_ctx
print(json.dumps([query_ollama_num_ctx("fixture:latest", sys.argv[1], key) for key in sys.argv[2:]]))
"""
    child = subprocess.run(
        [sys.executable, "-c", probe, url, *keys], capture_output=True, text=True, timeout=45, check=True,
    )
    return json.loads(child.stdout.splitlines()[-1])


@pytest.mark.parametrize("first,second", [("route-large", "route-small"), ("route-small", "route-large")])
def test_startup_options_follow_the_credential_across_processes(ollama_gateway, first, second):
    url, shows, windows = ollama_gateway
    assert _startup_options(url, first) == (windows[first], windows[first])
    assert _query_in_child(url, second, first) == [windows[second], windows[first]]
    assert _startup_options(url, second) == (windows[second], windows[second])
    assert _startup_options(url, "unused", override=98_304, cap=65_536) == (98_304, 98_304)
    assert _startup_options(url, "route-large", cap=65_536) == (65_536, 65_536)
    assert shows == [first, second]


@pytest.mark.parametrize("key,alias", [("", "no-key-required"), ("no-key-required", "")], ids=["empty", "placeholder"])
def test_keyless_upgrade_ignores_legacy_num_ctx_across_processes(ollama_gateway, key, alias):
    url, shows, windows = ollama_gateway
    root = url.removesuffix("/v1")
    target = f"{root}|fixture:latest"
    # Before route scoping, even an authenticated response went into this bare row.
    model_metadata._local_probe_disk_put("server_type", root, "ollama")
    model_metadata._local_probe_disk_put("ollama_num_ctx", target, windows["route-large"])
    cache = model_metadata._local_probe_disk_cache_path()
    before = json.loads(cache.read_text(encoding="utf-8"))

    windows[""] = 81_920
    assert _query_in_child(url, key) == [81_920]
    assert _startup_options(url, alias) == (81_920, 81_920)
    assert shows == [""]

    # Expire just the new row. A failed refresh must not resurrect the still-fresh legacy answer.
    rows = json.loads(cache.read_text(encoding="utf-8"))
    rows[f"ollama_num_ctx:v2:{target}"]["ts"] = time.time() - 301
    cache.write_text(json.dumps(rows), encoding="utf-8")
    del windows[""]
    assert query_ollama_num_ctx("fixture:latest", url, key) is None
    windows[""] = 98_304
    assert _startup_options(url, key) == (98_304, 98_304)
    assert _query_in_child(url, alias) == [98_304]
    assert shows == ["", "", ""]
    after = json.loads(cache.read_text(encoding="utf-8"))
    assert all(after[name] == row for name, row in before.items())


def test_token_source_recovery_and_warm_reuse(ollama_gateway):
    url, shows, windows = ollama_gateway
    windows[""] = 81_920  # The public route succeeds even if the token source fails.

    def mint():
        # A config edit while key_cmd runs must not put the new route's response in the old row.
        save_config({"model": {"base_url": url, "default_headers": {"X-Route": "route-large"}}})
        return "route-small"

    failed = MagicMock(cache_identity="fixture-command", side_effect=RuntimeError("source unavailable"))
    assert query_ollama_num_ctx("fixture:latest", url, failed) is None
    assert _startup_options(url, MagicMock(cache_identity="fixture-command", side_effect=mint)) == (65_536, 65_536)
    save_config({"model": {"base_url": url}})
    warm = MagicMock(cache_identity="fixture-command", return_value="route-small")
    assert _startup_options(url, warm) == (65_536, 65_536)
    warm.assert_not_called()
    # No stable identity means no disk reuse, even for the same callable.
    opaque = iter(["route-large", "route-small"]).__next__
    assert _startup_options(url, opaque) == (131_072, 131_072)
    assert _startup_options(url, opaque) == (65_536, 65_536)
    assert shows == ["route-small", "route-large", "route-small"]
    saved = model_metadata._local_probe_disk_cache_path().read_text(encoding="utf-8")
    assert all(secret not in saved for secret in ("fixture-command", "minted:", "route-small", "route-large"))


@pytest.mark.parametrize("routing", ["configured-key", "header-only", "header-with-bearer"])
def test_configured_route_ignores_legacy_row_and_retries_failures(ollama_gateway, routing):
    url, shows, windows = ollama_gateway
    legacy = f"{url.removesuffix('/v1')}|fixture:latest"
    model_metadata._local_probe_disk_put("ollama_num_ctx", legacy, 81_920)

    def configure(route):
        auth = {"api_key": route} if routing == "configured-key" else {"default_headers": {"X-Route": route}}
        save_config({"model": {"provider": "custom", "base_url": url, "default": "fixture:latest", **auth}})

    def query():
        return query_ollama_num_ctx("fixture:latest", url, "same-bearer" if routing == "header-with-bearer" else "")

    configure("route-large")
    assert query() == 131_072
    configure("route-small")
    del windows["route-small"]
    assert query() is None
    windows["route-small"] = 65_536
    assert query() == 65_536
    configure("route-large")
    assert query() == 131_072
    assert shows == ["route-large", "route-small", "route-small"]
    assert model_metadata._local_probe_disk_get("ollama_num_ctx", legacy) == 81_920
    saved = model_metadata._local_probe_disk_cache_path().read_text(encoding="utf-8")
    assert all(secret not in saved for secret in (*windows, "same-bearer", "X-Route"))


class TestQueryOllamaSupportsVision:
    """Test Ollama /api/show vision capability detection."""

    def test_returns_true_when_capabilities_include_vision(self):
        show_data = {"capabilities": ["completion", "vision"]}
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_supports_vision("gemma4:e2b", "http://localhost:11434/v1")

        assert result is True


    def test_falls_back_to_model_info_vision_block_count(self):
        show_data = {"model_info": {"gemma3.vision.block_count": 27}}
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_supports_vision("llava", "http://localhost:11434")

        assert result is True

    def test_returns_none_for_non_ollama_server(self):
        with patch("agent.model_metadata.detect_local_server_type", return_value="vllm"):
            result = query_ollama_supports_vision("llava", "http://localhost:8000/v1")
        assert result is None


# ═══════════════════════════════════════════════════════════════════════
# Level 3: init-order — compressor window must clamp to effective num_ctx
# (#57275 residual claim 3 / #60103 init-order half)
# ═══════════════════════════════════════════════════════════════════════


def _build_agent(cfg, probed_ctx, base_url="http://localhost:11434/v1"):
    import agent.compaction.context_compressor as cc_mod
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("hermes_cli.config.load_config_readonly", return_value=cfg),
        patch(
            "agent.model_metadata.get_model_context_length",
            return_value=probed_ctx,
        ),
        patch.object(
            cc_mod, "get_model_context_length", return_value=probed_ctx,
        ),
    ):
        from run_agent import AIAgent
        return AIAgent(
            model="gemma3:27b",
            api_key="ollama",
            base_url=base_url,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )


class TestCompressorClampsToNumCtx:
    """A config setting ONLY model.ollama_num_ctx (no model.context_length)
    must not leave the compressor targeting the probed model window while
    requests run at the smaller served num_ctx."""

    def test_num_ctx_only_config_clamps_compressor_window(self):
        agent = _build_agent(
            {"agent": {}, "model": {"ollama_num_ctx": 65536}}, probed_ctx=262144
        )
        assert agent._ollama_num_ctx == 65536
        # The compressor must target the served window, not the probed 256K —
        # otherwise its trigger sits far above what the server accepts and
        # compaction never fires (#57275 claim 3).
        assert agent.context_compressor.context_length == 65536
        assert agent.context_compressor.threshold_tokens < 65536

    def test_larger_num_ctx_does_not_inflate_compressor_window(self):
        agent = _build_agent(
            {"agent": {}, "model": {"ollama_num_ctx": 131072}}, probed_ctx=65536
        )
        # num_ctx above the resolved window must not RAISE the compressor
        # window: the clamp is one-directional.
        assert agent.context_compressor.context_length == 65536


class TestServedNumCtxSatisfiesTheFloor:
    """#100437: the 64K floor judges the window a local Ollama server actually serves. A Modelfile
    or model.ollama_num_ctx at 64K+ is usable even when the GGUF metadata advertises 40K, so
    construction must succeed; the compressor still targets the smaller probed window."""

    def test_explicit_num_ctx_above_the_floor_admits_a_small_metadata_window(self):
        agent = _build_agent({"agent": {}, "model": {"ollama_num_ctx": 65536}}, probed_ctx=40960)
        assert agent._ollama_num_ctx == 65536
        assert agent.context_compressor.context_length == 40960  # one-directional clamp unchanged

    def test_served_window_counts_only_for_a_local_endpoint(self):
        """Only a local server honours num_ctx; a stale override must not admit a hosted 40K model."""
        with pytest.raises(ValueError, match="below the minimum"):
            _build_agent({"agent": {}, "model": {"ollama_num_ctx": 65536}}, probed_ctx=40960,
                         base_url="https://openrouter.ai/api/v1")


class TestFloorRefusalNamesTheLocalServerHonestly:
    """#87075: a local OpenAI-compatible server without /api/show (llama.cpp, vLLM) that serves a
    sub-64K window must get server-agnostic guidance — raise the server's context or set
    model.ollama_num_ctx — while a hosted route keeps the model.context_length advice."""

    def test_local_refusal_names_server_flag_and_num_ctx_key(self):
        with pytest.raises(ValueError) as exc:
            _build_agent({"agent": {}, "model": {}}, probed_ctx=32768, base_url="http://127.0.0.1:8422/v1")
        msg = str(exc.value)
        assert "model.ollama_num_ctx" in msg

    def test_hosted_refusal_keeps_context_length_advice(self):
        with pytest.raises(ValueError, match="model.context_length") as exc:
            _build_agent({"agent": {}, "model": {}}, probed_ctx=32768, base_url="https://openrouter.ai/api/v1")
        assert "ollama_num_ctx" not in str(exc.value)
