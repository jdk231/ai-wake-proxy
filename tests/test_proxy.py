from __future__ import annotations

import asyncio
import json
import socket
import sys
from pathlib import Path

import aiohttp
from aiohttp import web
import pytest
import pytest_asyncio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as proxy_app


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class FakeDockerAndBackends:
    """Simulates Docker Engine API + Chatterbox + ComfyUI backends on localhost."""

    def __init__(self) -> None:
        self.docker_port = get_free_port()
        self.chatterbox_backend_port = get_free_port()
        self.comfyui_backend_port = get_free_port()

        self.containers: dict[str, dict] = {
            "chatterbox-tts": {
                "running": False,
                "starts": 0,
                "stops": 0,
                "ip": "127.0.0.1",
            },
            "ComfyUI-Nvidia-Docker": {
                "running": False,
                "starts": 0,
                "stops": 0,
                "ip": "127.0.0.1",
            },
        }
        self.chatterbox_loaded = False
        self.chatterbox_voices = ["joe_voice.wav"]
        self.comfy_queue_running: list = []
        self.comfy_queue_pending: list = []

        self._runners: list[web.AppRunner] = []

    async def start(self) -> None:
        # 1. Fake Docker API
        dapp = web.Application()
        dapp.router.add_get("/containers/{name}/json", self._docker_inspect)
        dapp.router.add_post("/containers/{name}/start", self._docker_start)
        dapp.router.add_post("/containers/{name}/stop", self._docker_stop)
        await self._run_app(dapp, self.docker_port)

        # 2. Fake Chatterbox backend
        capp = web.Application()
        capp.router.add_get("/", self._cb_index)
        capp.router.add_get("/api/model-info", self._cb_model_info)
        capp.router.add_get("/get_reference_files", self._cb_refs)
        capp.router.add_get("/get_predefined_voices", self._cb_predefined)
        capp.router.add_post("/tts", self._cb_tts)
        capp.router.add_post("/upload_reference", self._cb_upload)
        await self._run_app(capp, self.chatterbox_backend_port)

        # 3. Fake ComfyUI backend
        uapp = web.Application()
        uapp.router.add_get("/", self._comfy_index)
        uapp.router.add_get("/system_stats", self._comfy_stats)
        uapp.router.add_get("/queue", self._comfy_queue)
        uapp.router.add_get("/prompt", self._comfy_prompt_get)
        uapp.router.add_post("/prompt", self._comfy_prompt_post)
        uapp.router.add_post("/api/prompt", self._comfy_prompt_post)
        uapp.router.add_get("/static/app.js", self._comfy_static_304)
        uapp.router.add_get("/ws", self._comfy_ws)
        await self._run_app(uapp, self.comfyui_backend_port)

    async def _run_app(self, app: web.Application, port: int) -> None:
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", port)
        await site.start()
        self._runners.append(runner)

    async def close(self) -> None:
        for r in self._runners:
            await r.cleanup()
        self._runners.clear()

    # --- Docker API handlers ---

    async def _docker_inspect(self, request: web.Request) -> web.Response:
        name = request.match_info["name"]
        c = self.containers.get(name)
        if not c:
            return web.Response(status=404, text="not found")
        return web.json_response(
            {
                "Name": f"/{name}",
                "State": {
                    "Running": c["running"],
                    "Status": "running" if c["running"] else "exited",
                },
                "HostConfig": {"NetworkMode": "slproxy"},
                "NetworkSettings": {
                    "IPAddress": c["ip"] if c["running"] else "",
                    "Networks": {
                        "slproxy": {"IPAddress": c["ip"] if c["running"] else ""}
                    },
                },
            }
        )

    async def _docker_start(self, request: web.Request) -> web.Response:
        name = request.match_info["name"]
        c = self.containers.get(name)
        if not c:
            return web.Response(status=404, text="not found")
        if c["running"]:
            return web.Response(status=304)
        c["running"] = True
        c["starts"] += 1
        if name == "chatterbox-tts":
            self.chatterbox_loaded = False

            async def _finish_load() -> None:
                await asyncio.sleep(0.25)
                if c["running"]:
                    self.chatterbox_loaded = True

            asyncio.create_task(_finish_load())
        return web.Response(status=204)

    async def _docker_stop(self, request: web.Request) -> web.Response:
        name = request.match_info["name"]
        c = self.containers.get(name)
        if not c:
            return web.Response(status=404, text="not found")
        if not c["running"]:
            return web.Response(status=304)
        await asyncio.sleep(0.15)
        c["running"] = False
        c["stops"] += 1
        if name == "chatterbox-tts":
            self.chatterbox_loaded = False
        return web.Response(status=204)

    # --- Fake Chatterbox handlers ---

    def _require_running(self, name: str) -> None:
        if not self.containers[name]["running"]:
            raise web.HTTPServiceUnavailable(text="container stopped")

    async def _cb_index(self, request: web.Request) -> web.Response:
        self._require_running("chatterbox-tts")
        return web.Response(text="<html>Chatterbox UI</html>", content_type="text/html")

    async def _cb_model_info(self, request: web.Request) -> web.Response:
        self._require_running("chatterbox-tts")
        return web.json_response({"loaded": self.chatterbox_loaded, "device": "cuda"})

    async def _cb_refs(self, request: web.Request) -> web.Response:
        self._require_running("chatterbox-tts")
        return web.json_response(self.chatterbox_voices)

    async def _cb_predefined(self, request: web.Request) -> web.Response:
        self._require_running("chatterbox-tts")
        return web.json_response([{"id": "Emily.wav", "display_name": "Emily"}])

    async def _cb_tts(self, request: web.Request) -> web.Response:
        self._require_running("chatterbox-tts")
        if not self.chatterbox_loaded:
            return web.Response(status=503, text="model not loaded")
        body = await request.json()
        fake_wav = b"RIFF" + (body.get("text", "").encode("utf-8") * 4)
        return web.Response(body=fake_wav, content_type="audio/wav")

    async def _cb_upload(self, request: web.Request) -> web.Response:
        self._require_running("chatterbox-tts")
        self.chatterbox_voices.append("new_voice.wav")
        return web.json_response({"uploaded_files": ["new_voice.wav"]})

    # --- Fake ComfyUI handlers ---

    async def _comfy_index(self, request: web.Request) -> web.Response:
        self._require_running("ComfyUI-Nvidia-Docker")
        return web.Response(text="<html>ComfyUI Live App</html>", content_type="text/html")

    async def _comfy_stats(self, request: web.Request) -> web.Response:
        self._require_running("ComfyUI-Nvidia-Docker")
        return web.json_response({"system": {"os": "linux"}})

    async def _comfy_queue(self, request: web.Request) -> web.Response:
        self._require_running("ComfyUI-Nvidia-Docker")
        return web.json_response(
            {
                "queue_running": self.comfy_queue_running,
                "queue_pending": self.comfy_queue_pending,
            }
        )

    async def _comfy_prompt_get(self, request: web.Request) -> web.Response:
        self._require_running("ComfyUI-Nvidia-Docker")
        return web.json_response({"exec_info": {"queue_remaining": len(self.comfy_queue_running)}})

    async def _comfy_prompt_post(self, request: web.Request) -> web.Response:
        self._require_running("ComfyUI-Nvidia-Docker")
        data = await request.json()
        return web.json_response({"prompt_id": "abc-123", "echo": data.get("client_id")})

    async def _comfy_static_304(self, request: web.Request) -> web.Response:
        self._require_running("ComfyUI-Nvidia-Docker")
        return web.Response(status=304, headers={"ETag": '"v1"'})

    async def _comfy_ws(self, request: web.Request) -> web.WebSocketResponse:
        self._require_running("ComfyUI-Nvidia-Docker")
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "status", "client_id": request.query.get("clientId")})
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                await ws.send_str("echo:" + msg.data)
            elif msg.type == aiohttp.WSMsgType.BINARY:
                await ws.send_bytes(b"bin:" + msg.data)
        return ws


@pytest_asyncio.fixture
async def env(tmp_path: Path):
    fake = FakeDockerAndBackends()
    await fake.start()

    cb_proxy_port = get_free_port()
    comfy_proxy_port = get_free_port()
    dash_port = get_free_port()

    services_cfg = [
        proxy_app.ServiceConfig.from_dict(
            {
                "name": "chatterbox",
                "display_name": "Chatterbox TTS",
                "container": "chatterbox-tts",
                "listen_host": "127.0.0.1",
                "listen_port": cb_proxy_port,
                "internal_port": fake.chatterbox_backend_port,
                "idle_timeout_sec": 2,
                "wake_timeout_sec": 10,
                "health_path": "/api/model-info",
                "health_json_field": "loaded",
                "health_fallback_path": "/get_reference_files",
                "passive_paths": ["/get_reference_files", "/get_predefined_voices", "/api/model-info"],
                "cache_when_sleeping": ["/get_reference_files", "/get_predefined_voices", "/api/model-info"],
                "cache_defaults": {"/get_reference_files": [], "/get_predefined_voices": []},
                "cache_invalidate_on": ["POST /upload_reference"],
            }
        ),
        proxy_app.ServiceConfig.from_dict(
            {
                "name": "comfyui",
                "display_name": "ComfyUI",
                "container": "ComfyUI-Nvidia-Docker",
                "listen_host": "127.0.0.1",
                "listen_port": comfy_proxy_port,
                "internal_port": fake.comfyui_backend_port,
                "idle_timeout_sec": 2,
                "wake_timeout_sec": 10,
                "health_path": "/system_stats",
                "activity_mode": "comfyui_queue",
                "no_wake_paths": ["/ws", "/queue", "/system_stats", "GET /prompt"],
                "passive_paths": ["/ws", "/queue", "/system_stats", "GET /prompt"],
            }
        ),
    ]

    coord = proxy_app.WakeProxyCoordinator(
        services_cfg=services_cfg,
        docker_host=f"http://127.0.0.1:{fake.docker_port}",
        data_dir=tmp_path,
        dashboard_host="127.0.0.1",
        dashboard_port=dash_port,
        poll_interval_sec=0.4,
    )
    await coord.start()
    yield fake, coord, cb_proxy_port, comfy_proxy_port, dash_port
    await coord.stop()
    await fake.close()


@pytest.mark.asyncio
async def test_chatterbox_cache_blocking_wake_and_auto_sleep(env) -> None:
    fake, coord, cb_port, _, _ = env
    async with aiohttp.ClientSession() as client:
        # 1. Polling /get_reference_files while sleeping returns default [] without waking container
        async with client.get(f"http://127.0.0.1:{cb_port}/get_reference_files") as r:
            assert r.status == 200
            assert r.headers["X-Wake-Proxy-Cache"] == "default"
            assert await r.json() == []
        assert fake.containers["chatterbox-tts"]["starts"] == 0

        # 2. POST /tts wakes container, waits for model loaded=True, and returns WAV!
        async with client.post(
            f"http://127.0.0.1:{cb_port}/tts",
            json={"text": "hello world"},
        ) as r:
            assert r.status == 200
            body = await r.read()
            assert body.startswith(b"RIFF")
            assert b"hello world" in body
        assert fake.containers["chatterbox-tts"]["starts"] == 1

        # Wait briefly for background cache refresh to persist voices
        await asyncio.sleep(0.2)

        # 3. Upload a new voice -> invalidates and refreshes cache
        async with client.post(f"http://127.0.0.1:{cb_port}/upload_reference", data=b"wav") as r:
            assert r.status == 200
        await asyncio.sleep(0.2)

        # 4. Wait for idle auto-sleep (idle_timeout_sec=2)
        for _ in range(25):
            if not fake.containers["chatterbox-tts"]["running"]:
                break
            await asyncio.sleep(0.2)
        assert fake.containers["chatterbox-tts"]["running"] is False
        assert fake.containers["chatterbox-tts"]["stops"] == 1

        # 5. Polling /get_reference_files while sleeping now serves real cached voices (0 wakes!)
        async with client.get(f"http://127.0.0.1:{cb_port}/get_reference_files") as r:
            assert r.status == 200
            assert r.headers["X-Wake-Proxy-Cache"] == "hit"
            voices = await r.json()
            assert "joe_voice.wav" in voices
            assert "new_voice.wav" in voices
        assert fake.containers["chatterbox-tts"]["starts"] == 1


@pytest.mark.asyncio
async def test_comfyui_splash_websocket_queue_guard_and_no_wake_tab(env) -> None:
    fake, coord, _, comfy_port, _ = env
    async with aiohttp.ClientSession() as client:
        # 1. Forgotten tab trying /ws, GET /prompt, or modern /api/* polling does NOT wake ComfyUI
        for path in ("/prompt", "/queue", "/api/queue", "/api/prompt", "/api/userdata/settings.json"):
            async with client.get(f"http://127.0.0.1:{comfy_port}{path}") as r:
                assert r.status == 503
        # Asset probes (/favicon.ico, /robots.txt, /apple-touch-icon.png) do NOT wake either
        for asset in ("/favicon.ico", "/robots.txt", "/apple-touch-icon.png"):
            async with client.get(f"http://127.0.0.1:{comfy_port}{asset}") as r:
                assert r.status == 204
                assert r.headers["X-Wake-Proxy-Ignored"] == "asset-probe"
        # Background ping probes (e.g. Homarr HEAD / or non-browser GET /) do NOT wake ComfyUI
        async with client.head(f"http://127.0.0.1:{comfy_port}/") as r:
            assert r.status == 200
            assert r.headers["X-Wake-Proxy-Ignored"] == "head-probe"
        async with client.get(
            f"http://127.0.0.1:{comfy_port}/",
            headers={"Accept": "*/*", "User-Agent": "Homarr/1.0"},
        ) as r:
            assert r.status == 200
            assert r.headers["X-Wake-Proxy-Ignored"] == "non-browser-root-probe"
        with pytest.raises(aiohttp.WSServerHandshakeError) as exc_info:
            await client.ws_connect(f"ws://127.0.0.1:{comfy_port}/ws?clientId=tab1")
        assert exc_info.value.status == 503
        assert fake.containers["ComfyUI-Nvidia-Docker"]["starts"] == 0

        # 2. Browser GET / receives wake splash page and triggers background start
        async with client.get(
            f"http://127.0.0.1:{comfy_port}/",
            headers={"Accept": "text/html,application/xhtml+xml"},
        ) as r:
            assert r.status == 200
            html_body = await r.text()
            assert "Waking ComfyUI" in html_body

        # Poll internal status until running
        for _ in range(25):
            async with client.get(f"http://127.0.0.1:{comfy_port}/__wake_proxy/status") as r:
                st = await r.json()
                if st["state"] == "running":
                    break
            await asyncio.sleep(0.15)
        assert fake.containers["ComfyUI-Nvidia-Docker"]["running"] is True

        # 3. Browser GET / now returns real ComfyUI HTML
        async with client.get(
            f"http://127.0.0.1:{comfy_port}/",
            headers={"Accept": "text/html"},
        ) as r:
            assert r.status == 200
            assert "ComfyUI Live App" in await r.text()

        # 4. Bidirectional WebSocket (TEXT + BINARY frames + query string) works
        async with client.ws_connect(f"ws://127.0.0.1:{comfy_port}/ws?clientId=joe42") as ws:
            hello = await ws.receive_json()
            assert hello == {"type": "status", "client_id": "joe42"}
            await ws.send_str("ping-text")
            assert await ws.receive_str() == "echo:ping-text"
            await ws.send_bytes(b"\x89PNG\r\n")
            assert await ws.receive_bytes() == b"bin:\x89PNG\r\n"

        # 5. Active queue job prevents auto-sleep past idle_timeout_sec (2s)
        fake.comfy_queue_running = [["job-1"]]
        await asyncio.sleep(2.6)
        assert fake.containers["ComfyUI-Nvidia-Docker"]["running"] is True

        # 6. Clearing queue lets ComfyUI auto-sleep cleanly
        fake.comfy_queue_running = []
        for _ in range(25):
            if not fake.containers["ComfyUI-Nvidia-Docker"]["running"]:
                break
            await asyncio.sleep(0.2)
        assert fake.containers["ComfyUI-Nvidia-Docker"]["running"] is False

        # 7. POST /api/prompt wakes ComfyUI in blocking mode and returns prompt_id!
        async with client.post(
            f"http://127.0.0.1:{comfy_port}/api/prompt",
            json={"client_id": "joe42"},
        ) as r:
            assert r.status == 200
            payload = await r.json()
            assert payload == {"prompt_id": "abc-123", "echo": "joe42"}
        assert fake.containers["ComfyUI-Nvidia-Docker"]["starts"] == 2

        # 8. Upstream 304 Not Modified passes through cleanly
        async with client.get(f"http://127.0.0.1:{comfy_port}/static/app.js") as r:
            assert r.status == 304
            assert r.headers["ETag"] == '"v1"'

        # 9. Wake-during-stop race: concurrent stop + POST /prompt completes stop then wakes cleanly
        comfy_svc = coord.services["comfyui"]
        stop_task = asyncio.create_task(comfy_svc.sleep_now(reason="dashboard"))
        await asyncio.sleep(0.03)
        async with client.post(
            f"http://127.0.0.1:{comfy_port}/prompt",
            json={"client_id": "race-test"},
        ) as r:
            assert r.status == 200
            assert (await r.json())["echo"] == "race-test"
        await stop_task
        assert fake.containers["ComfyUI-Nvidia-Docker"]["running"] is True
        assert fake.containers["ComfyUI-Nvidia-Docker"]["starts"] == 3


@pytest.mark.asyncio
async def test_dashboard_controls(env) -> None:
    fake, _, _, _, dash_port = env
    async with aiohttp.ClientSession() as client:
        async with client.get(f"http://127.0.0.1:{dash_port}/healthz") as r:
            assert r.status == 200
        async with client.get(f"http://127.0.0.1:{dash_port}/") as r:
            assert r.status == 200
            assert "AI Wake Proxy" in await r.text()

        # Manual wake via dashboard
        async with client.post(f"http://127.0.0.1:{dash_port}/api/services/comfyui/wake") as r:
            assert r.status == 200
        for _ in range(25):
            async with client.get(f"http://127.0.0.1:{dash_port}/api/status") as r:
                data = await r.json()
                comfy = next(s for s in data["services"] if s["name"] == "comfyui")
                if comfy["state"] == "running":
                    break
            await asyncio.sleep(0.15)
        assert fake.containers["ComfyUI-Nvidia-Docker"]["running"] is True

        # Pause auto-sleep -> stays awake past timeout
        async with client.post(
            f"http://127.0.0.1:{dash_port}/api/services/comfyui/auto-sleep",
            json={"enabled": False},
        ) as r:
            assert r.status == 200
        await asyncio.sleep(2.5)
        assert fake.containers["ComfyUI-Nvidia-Docker"]["running"] is True

        # Manual Sleep Now -> stops immediately
        async with client.post(f"http://127.0.0.1:{dash_port}/api/services/comfyui/sleep") as r:
            assert r.status == 200
        assert fake.containers["ComfyUI-Nvidia-Docker"]["running"] is False
