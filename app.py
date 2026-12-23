#!/usr/bin/env python3
"""
AI Wake Proxy — Scale-to-zero HTTP & WebSocket proxy for GPU Docker containers.

Designed for Unraid + shared GPU servers (e.g., Ollama + Chatterbox TTS + ComfyUI):
  - Listens on each managed app's normal port (e.g., :8004, :8188).
  - Automatically starts the target Docker container on demand.
  - Shows a sleek auto-refreshing splash page for browsers; blocks transparently
    for API clients (like article-to-audio) until the model is actually loaded.
  - Caches passive GET metadata (e.g., Chatterbox voice lists) on disk so polling
    clients stay green and populated while the GPU container sleeps at 0% VRAM.
  - Polls ComfyUI's /queue and ignores passive WebSocket reconnects so forgotten
    browser tabs never prevent sleep or wake ComfyUI back up.
  - Exposes a dark-mode Status & Control Dashboard (default :3083).
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import datetime as dt
import hashlib
import html
import json
import logging
import os
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

import aiohttp
from aiohttp import web
import yaml

# ---------------------------------------------------------------------------
# Logging & Global Paths
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("ai-wake-proxy")

CONFIG_PATH = Path(os.environ.get("CONFIG_PATH", "/config/config.yaml"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
DOCKER_HOST = os.environ.get("DOCKER_HOST", "unix:///var/run/docker.sock").strip()
DASHBOARD_HOST = os.environ.get("DASHBOARD_HOST", "0.0.0.0")
DASHBOARD_PORT = int(os.environ.get("DASHBOARD_PORT", "3083"))
MAX_BODY_MB = int(os.environ.get("MAX_BODY_MB", "256"))

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

BUILTIN_ASSET_PROBES = [
    "GET /favicon.ico",
    "GET /robots.txt",
    "GET /site.webmanifest",
    "GET /apple-touch-icon*",
]

COMFYUI_BUILTIN_PASSIVE_PATHS = [
    "/ws",
    "/queue",
    "/system_stats",
    "GET /prompt",
    "/history",
    "/history/*",
    "/api/queue",
    "/api/system_stats",
    "GET /api/prompt",
    "/api/history",
    "/api/history/*",
    "GET /api/userdata",
    "GET /api/userdata/*",
    "GET /api/jobs",
    "GET /api/jobs/*",
    "GET /internal/*",
]


# ---------------------------------------------------------------------------
# Path / Method Matching Helpers
# ---------------------------------------------------------------------------


def parse_rule(raw: str) -> tuple[str | None, str]:
    """Parse 'GET /prompt' -> ('GET', '/prompt') or '/ws' -> (None, '/ws')."""
    s = raw.strip()
    if " " in s:
        method, path = s.split(None, 1)
        return method.upper(), path.strip()
    return None, s


def matches_rule(method: str, path: str, rules: list[str]) -> bool:
    m = method.upper()
    for raw in rules:
        rule_method, rule_path = parse_rule(raw)
        if rule_method is not None and rule_method != m:
            continue
        if rule_path.endswith("*"):
            if path.startswith(rule_path[:-1]):
                return True
        elif path == rule_path:
            return True
    return False


def is_browser_navigation(request: web.Request) -> bool:
    if request.method.upper() != "GET":
        return False
    if request.headers.get("Upgrade", "").lower() == "websocket":
        return False
    accept = request.headers.get("Accept", "").lower()
    if "text/html" not in accept:
        return False
    sec_dest = request.headers.get("Sec-Fetch-Dest", "").lower()
    if sec_dest and sec_dest not in ("document", "iframe", "empty"):
        return False
    return True


def filter_request_headers(headers: Any) -> dict[str, str]:
    connection_tokens = {
        tok.strip().lower()
        for tok in headers.get("Connection", "").split(",")
        if tok.strip()
    }
    out: dict[str, str] = {}
    for k, v in headers.items():
        kl = k.lower()
        if kl in HOP_BY_HOP_HEADERS or kl in connection_tokens:
            continue
        if kl == "host":
            continue
        out[k] = v
    return out


def filter_response_headers(headers: Any) -> list[tuple[str, str]]:
    connection_tokens = {
        tok.strip().lower()
        for tok in headers.get("Connection", "").split(",")
        if tok.strip()
    }
    out: list[tuple[str, str]] = []
    for k, v in headers.items():
        kl = k.lower()
        if kl in HOP_BY_HOP_HEADERS or kl in connection_tokens:
            continue
        out.append((k, v))
    return out


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Docker Engine API Client (Unix socket or HTTP DOCKER_HOST)
# ---------------------------------------------------------------------------


@dataclass
class ContainerInfo:
    exists: bool
    running: bool
    status: str  # running, exited, created, paused, restarting, missing, error
    ip: str | None = None
    network_mode: str = ""
    error: str = ""


class DockerClient:
    """Minimal async Docker Engine API client using aiohttp UnixConnector or HTTP."""

    def __init__(self, docker_host: str = DOCKER_HOST) -> None:
        self.docker_host = docker_host
        self._session: aiohttp.ClientSession | None = None
        if docker_host.startswith("unix://"):
            self._socket_path: str | None = docker_host[len("unix://") :]
            self._base_url = "http://docker"
        elif docker_host.startswith(("http://", "https://")):
            self._socket_path = None
            self._base_url = docker_host.rstrip("/")
        else:
            self._socket_path = docker_host
            self._base_url = "http://docker"

    async def start(self) -> None:
        if self._session is not None and not self._session.closed:
            return
        connector: aiohttp.BaseConnector
        if self._socket_path:
            connector = aiohttp.UnixConnector(path=self._socket_path)
        else:
            connector = aiohttp.TCPConnector()
        timeout = aiohttp.ClientTimeout(total=60)
        self._session = aiohttp.ClientSession(connector=connector, timeout=timeout)

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    def _url(self, path: str) -> str:
        return f"{self._base_url}{path}"

    async def inspect_container(self, name: str) -> ContainerInfo:
        await self.start()
        assert self._session is not None
        encoded = quote(name, safe="")
        try:
            async with self._session.get(self._url(f"/containers/{encoded}/json")) as resp:
                if resp.status == 404:
                    return ContainerInfo(exists=False, running=False, status="missing")
                if resp.status >= 400:
                    text = await resp.text()
                    return ContainerInfo(
                        exists=False,
                        running=False,
                        status="error",
                        error=f"Docker API HTTP {resp.status}: {text[:200]}",
                    )
                data = await resp.json()
        except Exception as exc:
            return ContainerInfo(exists=False, running=False, status="error", error=str(exc))

        state = data.get("State") or {}
        running = bool(state.get("Running", False))
        status = str(state.get("Status") or ("running" if running else "exited"))
        host_cfg = data.get("HostConfig") or {}
        network_mode = str(host_cfg.get("NetworkMode") or "")
        ip = self._extract_ip(data, network_mode)
        return ContainerInfo(
            exists=True,
            running=running,
            status=status,
            ip=ip,
            network_mode=network_mode,
        )

    @staticmethod
    def _extract_ip(inspect_data: dict[str, Any], network_mode: str) -> str | None:
        if network_mode == "host":
            return "127.0.0.1"
        net_settings = inspect_data.get("NetworkSettings") or {}
        networks = net_settings.get("Networks") or {}

        # Prefer standard bridge/custom bridge networks over ipvlan/macvlan (e.g. br0)
        # because host->ipvlan routing is blocked by Linux kernel by design.
        preferred: list[str] = []
        fallback: list[str] = []
        for net_name, cfg in networks.items():
            ip = (cfg or {}).get("IPAddress") or ""
            if not ip:
                continue
            nl = net_name.lower()
            if nl.startswith("br0") or "ipvlan" in nl or "macvlan" in nl:
                fallback.append(ip)
            else:
                preferred.append(ip)

        if preferred:
            return preferred[0]
        if fallback:
            return fallback[0]
        top_ip = net_settings.get("IPAddress") or ""
        return top_ip or None

    async def start_container(self, name: str) -> None:
        await self.start()
        assert self._session is not None
        encoded = quote(name, safe="")
        async with self._session.post(self._url(f"/containers/{encoded}/start")) as resp:
            if resp.status in (204, 304):
                return
            text = await resp.text()
            raise RuntimeError(
                f"Failed to start container '{name}' (HTTP {resp.status}): {text[:300]}"
            )

    async def stop_container(self, name: str, timeout: int = 15) -> None:
        await self.start()
        assert self._session is not None
        encoded = quote(name, safe="")
        async with self._session.post(
            self._url(f"/containers/{encoded}/stop?t={int(timeout)}"),
            timeout=aiohttp.ClientTimeout(total=timeout + 30),
        ) as resp:
            if resp.status in (204, 304):
                return
            text = await resp.text()
            raise RuntimeError(
                f"Failed to stop container '{name}' (HTTP {resp.status}): {text[:300]}"
            )


# ---------------------------------------------------------------------------
# Config Schema
# ---------------------------------------------------------------------------


@dataclass
class ServiceConfig:
    name: str
    display_name: str
    container: str
    listen_port: int
    internal_port: int
    listen_host: str = "0.0.0.0"
    upstream_url: str = ""
    idle_timeout_sec: int = 600
    wake_timeout_sec: int = 120
    stop_timeout_sec: int = 15
    health_path: str = "/"
    health_json_field: str = ""
    health_fallback_path: str = ""
    activity_mode: str = "http"  # "http" or "comfyui_queue"
    queue_poll_interval_sec: int = 15
    no_wake_paths: list[str] = field(default_factory=list)
    passive_paths: list[str] = field(default_factory=list)
    cache_when_sleeping: list[str] = field(default_factory=list)
    cache_defaults: dict[str, Any] = field(default_factory=dict)
    cache_invalidate_on: list[str] = field(default_factory=list)
    auto_sleep: bool = True
    ignore_head_when_sleeping: bool = True
    ignore_non_browser_root_when_sleeping: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ServiceConfig:
        name = str(raw["name"]).strip()
        listen_port = int(raw["listen_port"])
        activity_mode = str(raw.get("activity_mode", "http")).strip().lower()
        no_wake = [str(x) for x in (raw.get("no_wake_paths") or [])]
        passive = [str(x) for x in (raw.get("passive_paths") or [])]
        if activity_mode == "comfyui_queue":
            for rule in COMFYUI_BUILTIN_PASSIVE_PATHS:
                if rule not in no_wake:
                    no_wake.append(rule)
                if rule not in passive:
                    passive.append(rule)
        return cls(
            name=name,
            display_name=str(raw.get("display_name") or name),
            container=str(raw["container"]).strip(),
            listen_port=listen_port,
            internal_port=int(raw.get("internal_port", listen_port)),
            listen_host=str(raw.get("listen_host", "0.0.0.0")),
            upstream_url=str(raw.get("upstream_url", "")).strip().rstrip("/"),
            idle_timeout_sec=max(1, int(raw.get("idle_timeout_sec", 600))),
            wake_timeout_sec=max(2, int(raw.get("wake_timeout_sec", 120))),
            stop_timeout_sec=max(1, int(raw.get("stop_timeout_sec", 15))),
            health_path=str(raw.get("health_path", "/")),
            health_json_field=str(raw.get("health_json_field", "")).strip(),
            health_fallback_path=str(raw.get("health_fallback_path", "")).strip(),
            activity_mode=activity_mode,
            queue_poll_interval_sec=max(5, int(raw.get("queue_poll_interval_sec", 15))),
            no_wake_paths=no_wake,
            passive_paths=passive,
            cache_when_sleeping=[str(x) for x in (raw.get("cache_when_sleeping") or [])],
            cache_defaults=dict(raw.get("cache_defaults") or {}),
            cache_invalidate_on=[str(x) for x in (raw.get("cache_invalidate_on") or [])],
            auto_sleep=bool(raw.get("auto_sleep", True)),
            ignore_head_when_sleeping=bool(raw.get("ignore_head_when_sleeping", True)),
            ignore_non_browser_root_when_sleeping=bool(
                raw.get("ignore_non_browser_root_when_sleeping", True)
            ),
        )


DEFAULT_CONFIG_YAML = """\
# AI Wake Proxy Configuration
# Auto-starts GPU containers on demand and stops them when idle (0% VRAM).

dashboard:
  host: 0.0.0.0
  port: 3083

services:
  - name: chatterbox
    display_name: Chatterbox TTS
    container: chatterbox-tts
    listen_port: 8004
    internal_port: 8004
    idle_timeout_sec: 600        # 10 minutes idle -> docker stop (0% VRAM)
    wake_timeout_sec: 120
    stop_timeout_sec: 15
    health_path: /api/model-info
    health_json_field: loaded    # Wait until the TTS model is actually loaded in VRAM
    health_fallback_path: /get_reference_files
    activity_mode: http
    # Passive polls from article-to-audio do not reset the idle timer
    passive_paths:
      - /get_reference_files
      - /get_predefined_voices
      - /api/model-info
      - /favicon.ico
    # Served directly from disk cache while sleeping so article-to-audio stays green
    # and populated with your custom voices without waking the GPU!
    cache_when_sleeping:
      - /get_reference_files
      - /get_predefined_voices
      - /api/model-info
    cache_defaults:
      /get_reference_files: []
      /get_predefined_voices: []
      /api/model-info:
        loaded: false
        sleeping: true
    cache_invalidate_on:
      - POST /upload_reference

  - name: comfyui
    display_name: ComfyUI
    container: ComfyUI-Nvidia-Docker
    listen_port: 8188
    internal_port: 8188
    idle_timeout_sec: 900        # 15 minutes idle -> docker stop (0% VRAM)
    wake_timeout_sec: 120
    stop_timeout_sec: 15
    health_path: /system_stats
    activity_mode: comfyui_queue # Polls /queue; never sleeps mid-generation
    queue_poll_interval_sec: 15
    # Prevent forgotten background browser tabs from waking ComfyUI via WS/API polling
    no_wake_paths:
      - /ws
      - /queue
      - /system_stats
      - GET /prompt
      - /history
      - /history/*
      - /api/queue
      - /api/system_stats
      - GET /api/prompt
      - /api/history
      - /api/history/*
      - GET /api/userdata
      - GET /api/userdata/*
      - GET /api/jobs
      - GET /api/jobs/*
      - GET /internal/*
      - /favicon.ico
    # Passive polling does not reset the idle timer (only real work + active queue do)
    passive_paths:
      - /ws
      - /queue
      - /system_stats
      - GET /prompt
      - /history
      - /history/*
      - /api/queue
      - /api/system_stats
      - GET /api/prompt
      - /api/history
      - /api/history/*
      - GET /api/userdata
      - GET /api/userdata/*
      - GET /api/jobs
      - GET /api/jobs/*
      - GET /internal/*
      - /favicon.ico
"""


def ensure_config_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(DEFAULT_CONFIG_YAML, encoding="utf-8")
        log.info("Created starter config at %s", path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data


# ---------------------------------------------------------------------------
# Disk Cache for Passive Endpoints While Sleeping
# ---------------------------------------------------------------------------


class SleepingCache:
    """Persists GET responses for cache_when_sleeping endpoints to /data/cache."""

    def __init__(self, base_dir: Path, service_name: str) -> None:
        self.dir = base_dir / "cache" / service_name
        self.dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, url_path: str) -> Path:
        digest = hashlib.sha256(url_path.encode("utf-8")).hexdigest()[:16]
        safe = url_path.strip("/").replace("/", "_") or "root"
        safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in safe)[:48]
        return self.dir / f"{safe}_{digest}.json"

    def save(self, url_path: str, status: int, content_type: str, body: bytes) -> None:
        p = self._entry_path(url_path)
        payload = {
            "path": url_path,
            "status": status,
            "content_type": content_type,
            "body_text": body.decode("utf-8", errors="replace"),
            "updated_at": utc_now_iso(),
        }
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(p)

    def load(self, url_path: str) -> dict[str, Any] | None:
        p = self._entry_path(url_path)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def list_entries(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if not self.dir.exists():
            return items
        for p in sorted(self.dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                items.append(
                    {
                        "path": data.get("path", p.stem),
                        "updated_at": data.get("updated_at"),
                        "bytes": len(data.get("body_text", "")),
                    }
                )
            except Exception:
                continue
        return items


# ---------------------------------------------------------------------------
# Event Log Ring Buffer
# ---------------------------------------------------------------------------


class EventLog:
    def __init__(self, maxlen: int = 120) -> None:
        self._items: collections.deque[dict[str, str]] = collections.deque(maxlen=maxlen)

    def add(self, service: str, message: str, level: str = "info") -> None:
        entry = {
            "ts": utc_now_iso(),
            "service": service,
            "level": level,
            "message": message,
        }
        self._items.appendleft(entry)
        log_fn = getattr(log, level if level in ("info", "warning", "error") else "info")
        log_fn("[%s] %s", service, message)

    def recent(self, limit: int = 40) -> list[dict[str, str]]:
        return list(self._items)[:limit]


# ---------------------------------------------------------------------------
# Per-Service Runtime & Proxy Server
# ---------------------------------------------------------------------------


class ManagedService:
    def __init__(
        self,
        cfg: ServiceConfig,
        docker: DockerClient,
        http_client: aiohttp.ClientSession,
        events: EventLog,
        data_dir: Path,
    ) -> None:
        self.cfg = cfg
        self.docker = docker
        self.http_client = http_client
        self.events = events
        self.cache = SleepingCache(data_dir, cfg.name)

        self.auto_sleep_enabled: bool = cfg.auto_sleep
        self.state: str = "sleeping"  # sleeping, waking, running, stopping, missing, error
        self.status_detail: str = "Initializing"
        self.last_error: str = ""
        self.upstream_base: str | None = cfg.upstream_url or None

        self.last_activity_mono: float = time.monotonic()
        self.started_mono: float | None = None
        self.wake_started_mono: float | None = None
        self.in_flight_http: int = 0
        self.active_websockets: int = 0
        self.queue_running: int = 0
        self.queue_pending: int = 0

        self._wake_lock = asyncio.Lock()
        self._wake_task: asyncio.Task[str] | None = None
        self._stop_lock = asyncio.Lock()
        self._runner: web.AppRunner | None = None

    def touch_activity(self) -> None:
        self.last_activity_mono = time.monotonic()

    def _resolve_base_from_info(self, info: ContainerInfo) -> str | None:
        if self.cfg.upstream_url:
            return self.cfg.upstream_url
        if info.ip:
            return f"http://{info.ip}:{self.cfg.internal_port}"
        return None

    async def sync_initial_state(self) -> None:
        info = await self.docker.inspect_container(self.cfg.container)
        if not info.exists:
            self.state = "missing" if info.status == "missing" else "error"
            self.status_detail = info.error or f"Container '{self.cfg.container}' not found"
            self.last_error = self.status_detail
            self.events.add(self.cfg.name, self.status_detail, level="warning")
            return

        if info.running:
            self.upstream_base = self._resolve_base_from_info(info)
            self.state = "running"
            self.status_detail = "Running"
            self.started_mono = time.monotonic()
            self.touch_activity()
            self.events.add(
                self.cfg.name,
                f"Detected already-running container '{self.cfg.container}' ({self.upstream_base}); idle timer started ({self.cfg.idle_timeout_sec}s)",
            )
            asyncio.create_task(self.refresh_cached_paths())
        else:
            self.state = "sleeping"
            self.status_detail = "Stopped (0% VRAM)"
            self.upstream_base = self.cfg.upstream_url or None
            self.events.add(
                self.cfg.name,
                f"Container '{self.cfg.container}' is stopped — ready to wake on :{self.cfg.listen_port}",
            )

    async def _check_upstream_ready(self, base_url: str) -> tuple[bool, str]:
        """Return (is_ready, human_detail)."""
        health_url = f"{base_url}{self.cfg.health_path}"
        try:
            async with self.http_client.get(
                health_url, timeout=aiohttp.ClientTimeout(total=3.0)
            ) as resp:
                if resp.status == 404 and self.cfg.health_fallback_path:
                    fb_url = f"{base_url}{self.cfg.health_fallback_path}"
                    async with self.http_client.get(
                        fb_url, timeout=aiohttp.ClientTimeout(total=3.0)
                    ) as fb:
                        if 200 <= fb.status < 400:
                            return True, "Ready"
                        return False, f"Fallback health HTTP {fb.status}"

                if 200 <= resp.status < 400:
                    if self.cfg.health_json_field:
                        try:
                            payload = await resp.json(content_type=None)
                        except Exception:
                            return False, "Waiting for JSON health payload…"
                        if isinstance(payload, dict) and bool(
                            payload.get(self.cfg.health_json_field)
                        ):
                            return True, "Model loaded & ready"
                        return (
                            False,
                            f"Container up, loading model ({self.cfg.health_json_field}=false)…",
                        )
                    return True, "Ready"
                return False, f"Waiting for HTTP 200 (got {resp.status})…"
        except Exception:
            return False, "Starting server & initializing GPU…"

    async def ensure_awake(self, reason: str = "request") -> str:
        """Start container if needed and wait until healthy. Returns upstream base URL."""
        # Fast path when already running and upstream is known
        if self.state == "running" and self.upstream_base:
            return self.upstream_base

        async with self._wake_lock:
            if self.state == "running" and self.upstream_base:
                return self.upstream_base
            if self._wake_task is None or self._wake_task.done():
                self._wake_task = asyncio.create_task(self._do_wake(reason))
            task = self._wake_task

        return await asyncio.shield(task)

    def start_wake_background(self, reason: str = "browser") -> None:
        if self.state == "running" and self.upstream_base:
            return
        if self._wake_task is None or self._wake_task.done():
            task = asyncio.create_task(self._do_wake(reason))
            task.add_done_callback(self._consume_bg_task_exception)
            self._wake_task = task

    @staticmethod
    def _consume_bg_task_exception(task: asyncio.Task[Any]) -> None:
        if not task.cancelled():
            with contextlib.suppress(Exception):
                task.exception()

    async def _do_wake(self, reason: str) -> str:
        # Wait for any in-progress container stop to finish before inspecting/starting
        async with self._stop_lock:
            self.state = "waking"
            self.last_error = ""
            self.wake_started_mono = time.monotonic()
            self.status_detail = "Inspecting container…"

            info = await self.docker.inspect_container(self.cfg.container)
            if not info.exists:
                self.state = "missing" if info.status == "missing" else "error"
                self.last_error = info.error or f"Container '{self.cfg.container}' not found"
                self.status_detail = self.last_error
                self.events.add(self.cfg.name, self.last_error, level="error")
                raise RuntimeError(self.last_error)

            if not info.running:
                self.status_detail = f"Starting container '{self.cfg.container}'…"
                self.events.add(
                    self.cfg.name,
                    f"Waking '{self.cfg.container}' (triggered by {reason})",
                )
                try:
                    await self.docker.start_container(self.cfg.container)
                except Exception as exc:
                    self.state = "error"
                    self.last_error = str(exc)
                    self.status_detail = self.last_error
                    self.events.add(self.cfg.name, self.last_error, level="error")
                    raise

        deadline = time.monotonic() + self.cfg.wake_timeout_sec
        base_url: str | None = self.cfg.upstream_url or None

        while time.monotonic() < deadline:
            if not base_url:
                info = await self.docker.inspect_container(self.cfg.container)
                if not info.running:
                    self.state = "error"
                    self.last_error = (
                        f"Container '{self.cfg.container}' exited during startup (status={info.status})"
                    )
                    self.status_detail = self.last_error
                    self.events.add(self.cfg.name, self.last_error, level="error")
                    raise RuntimeError(self.last_error)
                base_url = self._resolve_base_from_info(info)
                if not base_url:
                    self.status_detail = "Waiting for container IP address…"
                    await asyncio.sleep(0.5)
                    continue

            ready, detail = await self._check_upstream_ready(base_url)
            self.status_detail = detail
            if ready:
                elapsed = time.monotonic() - (self.wake_started_mono or time.monotonic())
                self.upstream_base = base_url
                self.state = "running"
                self.status_detail = "Running"
                self.started_mono = time.monotonic()
                self.touch_activity()
                self.events.add(
                    self.cfg.name,
                    f"'{self.cfg.container}' ready in {elapsed:.1f}s ({base_url})",
                )
                asyncio.create_task(self.refresh_cached_paths())
                return base_url

            await asyncio.sleep(0.75)

        self.state = "error"
        self.last_error = (
            f"Timed out after {self.cfg.wake_timeout_sec}s waiting for '{self.cfg.container}' "
            f"({self.status_detail})"
        )
        self.status_detail = self.last_error
        self.events.add(self.cfg.name, self.last_error, level="error")
        raise TimeoutError(self.last_error)

    async def sleep_now(self, reason: str = "idle") -> bool:
        async with self._stop_lock:
            if self.state in ("sleeping", "stopping", "missing"):
                return False
            if reason.startswith("idle") and (
                self.state == "waking" or self.in_flight_http > 0
            ):
                return False
            self.state = "stopping"
            self.status_detail = f"Stopping ({reason})…"
            self.events.add(
                self.cfg.name,
                f"Stopping '{self.cfg.container}' ({reason}) to release GPU VRAM",
            )
            try:
                await self.docker.stop_container(
                    self.cfg.container, timeout=self.cfg.stop_timeout_sec
                )
            except Exception as exc:
                self.state = "error"
                self.last_error = str(exc)
                self.status_detail = self.last_error
                self.events.add(self.cfg.name, self.last_error, level="error")
                return False

            self.state = "sleeping"
            self.status_detail = "Stopped (0% VRAM)"
            self.upstream_base = self.cfg.upstream_url or None
            self.started_mono = None
            self.queue_running = 0
            self.queue_pending = 0
            self.events.add(self.cfg.name, f"'{self.cfg.container}' stopped (0% VRAM)")
            return True

    async def refresh_cached_paths(self) -> None:
        if not self.cfg.cache_when_sleeping:
            return
        if self.state != "running" or not self.upstream_base:
            return
        for path in self.cfg.cache_when_sleeping:
            url = f"{self.upstream_base}{path}"
            try:
                async with self.http_client.get(
                    url, timeout=aiohttp.ClientTimeout(total=10.0)
                ) as resp:
                    if resp.status == 200:
                        body = await resp.read()
                        ctype = resp.headers.get("Content-Type", "application/json")
                        self.cache.save(path, 200, ctype, body)
            except Exception as exc:
                log.debug("[%s] Cache refresh failed for %s: %s", self.cfg.name, path, exc)

    async def poll_idle_tick(self) -> None:
        """Called periodically by the background watchdog."""
        if self.state == "waking":
            return

        info = await self.docker.inspect_container(self.cfg.container)
        if not info.exists:
            self.state = "missing" if info.status == "missing" else "error"
            self.status_detail = info.error or f"Container '{self.cfg.container}' not found"
            return

        # Reconcile external manual starts/stops made in Unraid UI
        if not info.running:
            if self.state == "running":
                self.events.add(
                    self.cfg.name,
                    f"Detected external stop of '{self.cfg.container}'",
                )
            self.state = "sleeping"
            self.status_detail = "Stopped (0% VRAM)"
            self.upstream_base = self.cfg.upstream_url or None
            self.started_mono = None
            self.queue_running = 0
            self.queue_pending = 0
            return

        if self.state in ("sleeping", "error", "missing"):
            self.upstream_base = self._resolve_base_from_info(info)
            self.state = "running"
            self.status_detail = "Running"
            self.started_mono = time.monotonic()
            self.touch_activity()
            self.events.add(
                self.cfg.name,
                f"Detected external start of '{self.cfg.container}' ({self.upstream_base})",
            )
            asyncio.create_task(self.refresh_cached_paths())
            return

        # Refresh IP in case container restarted externally
        resolved = self._resolve_base_from_info(info)
        if resolved:
            self.upstream_base = resolved

        # Active HTTP work always resets idle timer
        if self.in_flight_http > 0:
            self.touch_activity()
            return

        # ComfyUI queue-aware check: never sleep while generating or queued!
        if self.cfg.activity_mode == "comfyui_queue" and self.upstream_base:
            try:
                async with self.http_client.get(
                    f"{self.upstream_base}/queue",
                    timeout=aiohttp.ClientTimeout(total=3.0),
                ) as resp:
                    if resp.status == 200:
                        q = await resp.json(content_type=None)
                        running_q = len(q.get("queue_running") or [])
                        pending_q = len(q.get("queue_pending") or [])
                        self.queue_running = running_q
                        self.queue_pending = pending_q
                        if running_q > 0 or pending_q > 0:
                            self.touch_activity()
                            return
            except Exception:
                pass

        if not self.auto_sleep_enabled:
            return

        idle_for = time.monotonic() - self.last_activity_mono
        if idle_for >= self.cfg.idle_timeout_sec:
            mins = idle_for / 60.0
            await self.sleep_now(reason=f"idle {mins:.1f}m")

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        idle_sec = max(0.0, now - self.last_activity_mono) if self.state == "running" else 0.0
        remaining_sec: float | None = None
        if self.state == "running" and self.auto_sleep_enabled:
            remaining_sec = max(0.0, self.cfg.idle_timeout_sec - idle_sec)
        wake_elapsed = (
            max(0.0, now - self.wake_started_mono)
            if self.state == "waking" and self.wake_started_mono
            else 0.0
        )
        return {
            "name": self.cfg.name,
            "display_name": self.cfg.display_name,
            "container": self.cfg.container,
            "listen_port": self.cfg.listen_port,
            "state": self.state,
            "status_detail": self.status_detail,
            "last_error": self.last_error,
            "upstream": self.upstream_base,
            "auto_sleep_enabled": self.auto_sleep_enabled,
            "idle_timeout_sec": self.cfg.idle_timeout_sec,
            "idle_sec": round(idle_sec, 1),
            "remaining_sec": round(remaining_sec, 1) if remaining_sec is not None else None,
            "wake_elapsed_sec": round(wake_elapsed, 1),
            "in_flight_http": self.in_flight_http,
            "active_websockets": self.active_websockets,
            "activity_mode": self.cfg.activity_mode,
            "queue_running": self.queue_running,
            "queue_pending": self.queue_pending,
            "cached_endpoints": self.cache.list_entries(),
            "cache_configured": self.cfg.cache_when_sleeping,
        }

    # -----------------------------------------------------------------------
    # Proxy HTTP / WebSocket Server
    # -----------------------------------------------------------------------

    async def start_listener(self) -> None:
        app = web.Application(client_max_size=MAX_BODY_MB * 1024 * 1024)
        app.router.add_get("/__wake_proxy/status", self._handle_internal_status)
        app.router.add_route("*", "/{tail:.*}", self._handle_proxy)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.cfg.listen_host, self.cfg.listen_port)
        await site.start()
        log.info(
            "[%s] Listening on %s:%d -> container '%s' (:%d)",
            self.cfg.name,
            self.cfg.listen_host,
            self.cfg.listen_port,
            self.cfg.container,
            self.cfg.internal_port,
        )

    async def stop_listener(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def _handle_internal_status(self, request: web.Request) -> web.Response:
        return web.json_response(self.snapshot())

    def _serve_sleeping_cache(self, path: str) -> web.Response:
        cached = self.cache.load(path)
        if cached is not None:
            return web.Response(
                status=int(cached.get("status", 200)),
                text=str(cached.get("body_text", "")),
                headers={
                    "Content-Type": str(cached.get("content_type", "application/json")),
                    "X-Wake-Proxy-Cache": "hit",
                    "X-Wake-Proxy-State": self.state,
                },
            )
        if path in self.cfg.cache_defaults:
            default_val = self.cfg.cache_defaults[path]
            body_text = (
                default_val
                if isinstance(default_val, str)
                else json.dumps(default_val)
            )
            return web.Response(
                status=200,
                text=body_text,
                headers={
                    "Content-Type": "application/json",
                    "X-Wake-Proxy-Cache": "default",
                    "X-Wake-Proxy-State": self.state,
                },
            )
        return web.Response(
            status=200,
            text="[]",
            headers={
                "Content-Type": "application/json",
                "X-Wake-Proxy-Cache": "empty",
                "X-Wake-Proxy-State": self.state,
            },
        )

    async def _handle_proxy(self, request: web.Request) -> web.StreamResponse:
        path = request.path
        method = request.method.upper()
        is_ws = request.headers.get("Upgrade", "").lower() == "websocket"
        is_browser = is_browser_navigation(request)
        is_asset_probe = not is_ws and matches_rule(method, path, BUILTIN_ASSET_PROBES)
        is_probe = (
            is_asset_probe
            or (method == "HEAD" and self.cfg.ignore_head_when_sleeping)
            or (
                method == "GET"
                and path == "/"
                and not is_browser
                and not is_ws
                and self.cfg.ignore_non_browser_root_when_sleeping
            )
        )
        is_passive = is_probe or matches_rule(method, path, self.cfg.passive_paths)
        remote = request.remote or "unknown"
        ua = (request.headers.get("User-Agent") or "").strip()
        ua_short = (ua[:40] + "…") if len(ua) > 40 else ua
        caller_info = f"from {remote}" + (f" · {ua_short}" if ua_short else "")
        force_wake = request.query.get("wake") == "1"

        # 1. Serve cached metadata immediately while sleeping (zero GPU wake!)
        if (
            method == "GET"
            and not is_ws
            and self.state != "running"
            and path in self.cfg.cache_when_sleeping
            and not force_wake
        ):
            return self._serve_sleeping_cache(path)

        # 1b. Ignore background health/ping/asset probes (Homarr pings, favicons, robots.txt)
        if self.state != "running" and not is_ws and not force_wake:
            if is_asset_probe:
                return web.Response(
                    status=204,
                    headers={
                        "X-Wake-Proxy-State": self.state,
                        "X-Wake-Proxy-Ignored": "asset-probe",
                    },
                )
            if method == "HEAD" and self.cfg.ignore_head_when_sleeping:
                return web.Response(
                    status=200,
                    headers={
                        "X-Wake-Proxy-State": self.state,
                        "X-Wake-Proxy-Ignored": "head-probe",
                    },
                )
            if (
                method == "GET"
                and path == "/"
                and not is_browser
                and self.cfg.ignore_non_browser_root_when_sleeping
            ):
                return web.json_response(
                    {
                        "service": self.cfg.name,
                        "state": self.state,
                        "sleeping": True,
                        "hint": "Open in a browser or add ?wake=1 to wake container",
                    },
                    status=200,
                    headers={
                        "X-Wake-Proxy-State": self.state,
                        "X-Wake-Proxy-Ignored": "non-browser-root-probe",
                    },
                )

        # 2. Do NOT wake sleeping containers on background/no-wake paths (e.g. ComfyUI /ws)
        if self.state != "running" and matches_rule(method, path, self.cfg.no_wake_paths):
            return web.json_response(
                {
                    "error": f"{self.cfg.display_name} is sleeping (0% VRAM)",
                    "state": self.state,
                },
                status=503,
                headers={"X-Wake-Proxy-State": self.state},
            )

        # 3. Browser navigation to a sleeping/waking service -> instant splash screen
        if self.state != "running" and is_browser:
            self.start_wake_background(reason=f"browser {method} {path} {caller_info}")
            return web.Response(
                status=200,
                text=render_wake_page(self.cfg.display_name, self.cfg.name),
                content_type="text/html",
                headers={"Cache-Control": "no-store"},
            )

        # 4. API / non-browser / POST request: buffer body if waking, then block until ready
        buffered_body: bytes | None = None
        if self.state != "running":
            if not is_ws:
                buffered_body = await request.read()
            try:
                base_url = await self.ensure_awake(reason=f"{method} {path} {caller_info}")
            except Exception as exc:
                return web.json_response(
                    {"error": f"Failed to wake {self.cfg.display_name}: {exc}"},
                    status=503,
                )
        else:
            base_url = self.upstream_base or await self.ensure_awake(
                reason=f"{method} {path} {caller_info}"
            )

        if not is_passive:
            self.touch_activity()

        if is_ws:
            return await self._proxy_websocket(request, base_url)
        return await self._proxy_http(request, base_url, buffered_body, is_passive)

    async def _proxy_http(
        self,
        request: web.Request,
        base_url: str,
        buffered_body: bytes | None,
        is_passive: bool,
    ) -> web.StreamResponse:
        raw_target = request.raw_path
        upstream_url = f"{base_url}{raw_target}"
        req_headers = filter_request_headers(request.headers)
        should_cache = (
            request.method.upper() == "GET"
            and request.path in self.cfg.cache_when_sleeping
        )
        if should_cache:
            # Request uncompressed JSON from upstream so we can cache and forward cleanly
            for k in list(req_headers.keys()):
                if k.lower() == "accept-encoding":
                    del req_headers[k]
            req_headers["Accept-Encoding"] = "identity"
        should_invalidate = matches_rule(
            request.method, request.path, self.cfg.cache_invalidate_on
        )

        # Read request body into memory if not already read (safe up to MAX_BODY_MB,
        # allows seamless retry if container restarted & IP changed).
        if buffered_body is None:
            buffered_body = await request.read()

        if not is_passive:
            self.in_flight_http += 1
        try:
            for attempt in range(2):
                try:
                    async with self.http_client.request(
                        method=request.method,
                        url=upstream_url,
                        headers=req_headers,
                        data=buffered_body if buffered_body else None,
                        allow_redirects=False,
                        auto_decompress=False,
                        timeout=aiohttp.ClientTimeout(total=None, sock_connect=15),
                    ) as up_resp:
                        resp_headers = filter_response_headers(up_resp.headers)
                        if up_resp.status in (204, 304) or request.method.upper() == "HEAD":
                            out = web.Response(status=up_resp.status)
                            for k, v in resp_headers:
                                if up_resp.status in (204, 304) and k.lower() == "content-length":
                                    continue
                                out.headers.add(k, v)
                            return out

                        if should_cache and up_resp.status == 200:
                            body = await up_resp.read()
                            # Only cache uncompressed UTF-8/JSON payloads
                            if not up_resp.headers.get("Content-Encoding"):
                                self.cache.save(
                                    request.path,
                                    200,
                                    up_resp.headers.get("Content-Type", "application/json"),
                                    body,
                                )
                            out = web.Response(status=up_resp.status, body=body)
                            for k, v in resp_headers:
                                if k.lower() != "content-length":
                                    out.headers.add(k, v)
                            return out

                        stream = web.StreamResponse(status=up_resp.status)
                        for k, v in resp_headers:
                            stream.headers.add(k, v)
                        await stream.prepare(request)
                        async for chunk in up_resp.content.iter_chunked(65536):
                            await stream.write(chunk)
                        await stream.write_eof()

                        if should_invalidate and up_resp.status < 400:
                            asyncio.create_task(self.refresh_cached_paths())
                        return stream
                except aiohttp.ClientConnectorError:
                    if attempt == 0:
                        # Container may have stopped externally or changed IP — re-wake once
                        self.state = "sleeping"
                        self.upstream_base = self.cfg.upstream_url or None
                        base_url = await self.ensure_awake(
                            reason=f"reconnect {request.method} {request.path}"
                        )
                        upstream_url = f"{base_url}{raw_target}"
                        continue
                    return web.json_response(
                        {"error": f"Unable to connect to {self.cfg.display_name}"},
                        status=502,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    return web.json_response(
                        {"error": f"Proxy error for {self.cfg.display_name}: {exc}"},
                        status=502,
                    )
        finally:
            if not is_passive:
                self.in_flight_http = max(0, self.in_flight_http - 1)
                self.touch_activity()

        return web.Response(status=502, text="Bad Gateway")

    async def _proxy_websocket(
        self, request: web.Request, base_url: str
    ) -> web.WebSocketResponse:
        ws_base = base_url.replace("http://", "ws://", 1).replace("https://", "wss://", 1)
        upstream_url = f"{ws_base}{request.raw_path}"

        protocols = [
            p.strip()
            for p in request.headers.get("Sec-WebSocket-Protocol", "").split(",")
            if p.strip()
        ]
        ws_headers: dict[str, str] = {}
        for h in ("Origin", "Cookie", "Authorization", "User-Agent"):
            if h in request.headers:
                ws_headers[h] = request.headers[h]

        try:
            up_ws = await self.http_client.ws_connect(
                upstream_url,
                headers=ws_headers,
                protocols=protocols or (),
                max_msg_size=MAX_BODY_MB * 1024 * 1024,
                autoclose=True,
                autoping=True,
            )
        except Exception as exc:
            return web.json_response(
                {"error": f"WebSocket upstream failed: {exc}"}, status=502
            )

        client_ws = web.WebSocketResponse(
            protocols=protocols or (),
            max_msg_size=MAX_BODY_MB * 1024 * 1024,
            autoclose=True,
            autoping=True,
        )
        await client_ws.prepare(request)
        self.active_websockets += 1

        async def client_to_up() -> None:
            async for msg in client_ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await up_ws.send_str(msg.data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    await up_ws.send_bytes(msg.data)
                elif msg.type == aiohttp.WSMsgType.CLOSE:
                    await up_ws.close(code=msg.data or 1000, message=msg.extra or b"")
                    break
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    break

        async def up_to_client() -> None:
            async for msg in up_ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await client_ws.send_str(msg.data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    await client_ws.send_bytes(msg.data)
                elif msg.type == aiohttp.WSMsgType.CLOSE:
                    await client_ws.close(code=msg.data or 1000, message=msg.extra or b"")
                    break
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    break

        t1 = asyncio.create_task(client_to_up())
        t2 = asyncio.create_task(up_to_client())
        try:
            done, pending = await asyncio.wait(
                {t1, t2}, return_when=asyncio.FIRST_COMPLETED
            )
            for p in pending:
                p.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await p
            for d in done:
                with contextlib.suppress(Exception):
                    d.result()
        finally:
            self.active_websockets = max(0, self.active_websockets - 1)
            with contextlib.suppress(Exception):
                await up_ws.close()
            with contextlib.suppress(Exception):
                await client_ws.close()

        return client_ws


# ---------------------------------------------------------------------------
# Splash Page & Dashboard HTML
# ---------------------------------------------------------------------------


def render_wake_page(display_name: str, service_name: str) -> str:
    safe_name = html.escape(display_name)
    safe_svc = html.escape(service_name)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Waking {safe_name}…</title>
  <style>
    :root {{ color-scheme: dark; }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; min-height: 100vh; display: grid; place-items: center;
      background: #0b0f17; color: #e6edf3;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    .card {{
      width: min(460px, 92vw); padding: 2rem; border-radius: 16px;
      background: #131a26; border: 1px solid #222d40;
      box-shadow: 0 20px 50px rgba(0,0,0,0.45); text-align: center;
    }}
    .spinner {{
      width: 48px; height: 48px; margin: 0 auto 1.25rem;
      border-radius: 50%; border: 3px solid #222d40; border-top-color: #58a6ff;
      animation: spin 0.9s linear infinite;
    }}
    @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
    h1 {{ margin: 0 0 0.5rem; font-size: 1.35rem; font-weight: 600; }}
    .detail {{ color: #93a4bc; font-size: 0.95rem; margin: 0 0 1.25rem; min-height: 1.4em; }}
    .meta {{
      display: inline-flex; gap: 0.75rem; align-items: center;
      padding: 0.4rem 0.85rem; border-radius: 999px;
      background: #0d131d; border: 1px solid #1f2a3c;
      color: #8b9bb4; font-size: 0.82rem; font-variant-numeric: tabular-nums;
    }}
    .err {{
      margin-top: 1rem; padding: 0.75rem; border-radius: 10px;
      background: rgba(248,81,73,0.12); border: 1px solid rgba(248,81,73,0.4);
      color: #ff9492; font-size: 0.85rem; display: none; text-align: left;
    }}
  </style>
</head>
<body>
  <div class="card">
    <div class="spinner" id="spinner"></div>
    <h1>Waking {safe_name}…</h1>
    <p class="detail" id="detail">Starting GPU container and loading model…</p>
    <div class="meta">
      <span>Service: {safe_svc}</span>
      <span>•</span>
      <span id="elapsed">0s</span>
    </div>
    <div class="err" id="err"></div>
  </div>
  <script>
    const startTs = Date.now();
    const detailEl = document.getElementById("detail");
    const elapsedEl = document.getElementById("elapsed");
    const errEl = document.getElementById("err");
    const spinnerEl = document.getElementById("spinner");

    setInterval(() => {{
      const s = Math.floor((Date.now() - startTs) / 1000);
      elapsedEl.textContent = s + "s";
    }}, 500);

    async function poll() {{
      try {{
        const res = await fetch("/__wake_proxy/status", {{ cache: "no-store" }});
        if (!res.ok) throw new Error("Status HTTP " + res.status);
        const data = await res.json();
        if (data.status_detail) detailEl.textContent = data.status_detail;
        if (data.state === "running") {{
          detailEl.textContent = "Ready! Opening {safe_name}…";
          window.location.reload();
          return;
        }}
        if (data.state === "error" || data.state === "missing") {{
          spinnerEl.style.display = "none";
          errEl.style.display = "block";
          errEl.textContent = data.last_error || data.status_detail || "Startup failed";
          return;
        }}
      }} catch (e) {{
        detailEl.textContent = "Waiting for proxy status…";
      }}
      setTimeout(poll, 1100);
    }}
    poll();
  </script>
</body>
</html>
"""


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AI Wake Proxy</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b0f17; --card: #131a26; --border: #222d40;
      --text: #e6edf3; --muted: #8b9bb4;
      --green: #3fb950; --blue: #58a6ff; --amber: #d29922; --red: #f85149;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; background: var(--bg); color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    .wrap { max-width: 980px; margin: 0 auto; padding: 2rem 1.25rem 3rem; }
    header {
      display: flex; justify-content: space-between; align-items: center;
      flex-wrap: wrap; gap: 1rem; margin-bottom: 1.5rem;
    }
    h1 { margin: 0; font-size: 1.5rem; font-weight: 650; letter-spacing: -0.01em; }
    .sub { color: var(--muted); font-size: 0.9rem; margin-top: 0.25rem; }
    .pill-summary {
      padding: 0.45rem 0.9rem; border-radius: 999px;
      background: var(--card); border: 1px solid var(--border);
      font-size: 0.85rem; color: var(--muted);
    }
    .grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 1rem; margin-bottom: 1.5rem;
    }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 1.25rem;
      display: flex; flex-direction: column; gap: 0.9rem;
    }
    .card-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.75rem; }
    .svc-title { font-size: 1.15rem; font-weight: 600; margin: 0; }
    .svc-meta { font-size: 0.8rem; color: var(--muted); margin-top: 0.2rem; font-family: ui-monospace, monospace; }
    .badge {
      padding: 0.25rem 0.65rem; border-radius: 999px; font-size: 0.78rem;
      font-weight: 600; white-space: nowrap; border: 1px solid transparent;
    }
    .badge-sleeping { background: rgba(63,185,80,0.12); color: #7ee787; border-color: rgba(63,185,80,0.3); }
    .badge-running { background: rgba(88,166,255,0.14); color: #79c0ff; border-color: rgba(88,166,255,0.35); }
    .badge-waking, .badge-stopping { background: rgba(210,153,34,0.15); color: #e3b341; border-color: rgba(210,153,34,0.35); }
    .badge-error, .badge-missing { background: rgba(248,81,73,0.14); color: #ff9492; border-color: rgba(248,81,73,0.35); }
    .detail { font-size: 0.88rem; color: var(--muted); }
    .bar-wrap {
      height: 6px; border-radius: 999px; background: #0d131d;
      overflow: hidden; border: 1px solid #1c2638;
    }
    .bar-fill { height: 100%; background: var(--blue); transition: width 0.5s ease; }
    .stats {
      display: flex; flex-wrap: wrap; gap: 0.65rem 1rem;
      font-size: 0.8rem; color: var(--muted); font-variant-numeric: tabular-nums;
    }
    .actions { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: auto; }
    button, a.btn {
      appearance: none; border: 1px solid var(--border); border-radius: 9px;
      background: #1a2333; color: var(--text); padding: 0.48rem 0.85rem;
      font-size: 0.84rem; font-weight: 500; cursor: pointer; text-decoration: none;
      transition: background 0.15s, border-color 0.15s;
    }
    button:hover, a.btn:hover { background: #233047; border-color: #354766; }
    button.primary { background: #1f6feb; border-color: #388bfd; }
    button.primary:hover { background: #2c7bf0; }
    button.danger { background: rgba(248,81,73,0.14); border-color: rgba(248,81,73,0.35); color: #ff9492; }
    button.danger:hover { background: rgba(248,81,73,0.24); }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .panel {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 1.15rem 1.25rem;
    }
    .panel h2 { margin: 0 0 0.75rem; font-size: 0.98rem; font-weight: 600; color: var(--muted); }
    .events {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem;
      max-height: 260px; overflow-y: auto; display: flex; flex-direction: column; gap: 0.35rem;
    }
    .ev { display: flex; gap: 0.65rem; line-height: 1.4; }
    .ev-ts { color: #64748b; white-space: nowrap; }
    .ev-svc { color: var(--blue); min-width: 88px; }
    .ev-msg { color: #cbd5e1; word-break: break-word; }
    .ev-error .ev-msg { color: #ff9492; }
    .ev-warning .ev-msg { color: #e3b341; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>AI Wake Proxy</h1>
        <div class="sub">Scale-to-zero GPU container manager (0% idle VRAM)</div>
      </div>
      <div class="pill-summary" id="summary">Loading…</div>
    </header>
    <div class="grid" id="cards"></div>
    <div class="panel">
      <h2>Recent Events</h2>
      <div class="events" id="events"></div>
    </div>
  </div>
  <script>
    function fmtDur(sec) {
      if (sec == null) return "—";
      sec = Math.max(0, Math.round(sec));
      const m = Math.floor(sec / 60);
      const s = sec % 60;
      return m + "m " + String(s).padStart(2, "0") + "s";
    }
    function fmtTime(iso) {
      try {
        return new Date(iso).toLocaleTimeString([], { hour12: false });
      } catch { return iso; }
    }
    function badgeLabel(svc) {
      if (svc.state === "sleeping") return "Sleeping · 0% VRAM";
      if (svc.state === "running") return "Running";
      if (svc.state === "waking") return "Waking (" + Math.round(svc.wake_elapsed_sec) + "s)";
      if (svc.state === "stopping") return "Stopping…";
      if (svc.state === "missing") return "Container Missing";
      return "Error";
    }
    async function postAction(url, body) {
      await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: body ? JSON.stringify(body) : "{}"
      });
      await refresh();
    }
    function esc(s) {
      return String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }
    async function refresh() {
      try {
        const res = await fetch("/api/status", { cache: "no-store" });
        const data = await res.json();
        const svcs = data.services || [];
        const awakeCount = svcs.filter(s => s.state === "running" || s.state === "waking").length;
        document.getElementById("summary").textContent =
          awakeCount === 0
            ? "All managed GPU containers sleeping (0% idle VRAM)"
            : awakeCount + " of " + svcs.length + " GPU container(s) active";

        const host = window.location.hostname;
        document.getElementById("cards").innerHTML = svcs.map(svc => {
          const openUrl = window.location.protocol + "//" + host + ":" + svc.listen_port + "/";
          const pct = svc.state === "running" && svc.remaining_sec != null
            ? Math.min(100, Math.max(0, (svc.remaining_sec / svc.idle_timeout_sec) * 100))
            : 0;
          const queueText = svc.activity_mode === "comfyui_queue"
            ? `<span>Queue: ${svc.queue_running} running / ${svc.queue_pending} pending</span>`
            : "";
          const cacheText = svc.cache_configured && svc.cache_configured.length
            ? `<span>Cached while sleeping: ${svc.cached_endpoints.length}/${svc.cache_configured.length}</span>`
            : "";
          const idleLine = svc.state === "running"
            ? (svc.auto_sleep_enabled
                ? (svc.in_flight_http > 0 || svc.queue_running > 0 || svc.queue_pending > 0
                    ? "Active workload — idle timer paused"
                    : "Sleeping in " + fmtDur(svc.remaining_sec))
                : "Auto-sleep paused")
            : (svc.status_detail || "");

          return `
            <div class="card">
              <div class="card-top">
                <div>
                  <div class="svc-title">${esc(svc.display_name)}</div>
                  <div class="svc-meta">${esc(svc.container)} · :${svc.listen_port}</div>
                </div>
                <span class="badge badge-${esc(svc.state)}">${esc(badgeLabel(svc))}</span>
              </div>
              <div class="detail">${esc(idleLine)}</div>
              ${svc.state === "running" ? `<div class="bar-wrap"><div class="bar-fill" style="width:${pct}%"></div></div>` : ""}
              <div class="stats">
                <span>Timeout: ${fmtDur(svc.idle_timeout_sec)}</span>
                <span>In-flight: ${svc.in_flight_http}</span>
                ${queueText}
                ${cacheText}
              </div>
              <div class="actions">
                <a class="btn" href="${esc(openUrl)}" target="_blank" rel="noopener">Open UI</a>
                ${svc.state === "sleeping"
                  ? `<button class="primary" onclick="postAction('/api/services/${esc(svc.name)}/wake')">Wake</button>`
                  : `<button class="danger" ${svc.state === "stopping" ? "disabled" : ""} onclick="postAction('/api/services/${esc(svc.name)}/sleep')">Sleep Now</button>`}
                <button onclick="postAction('/api/services/${esc(svc.name)}/auto-sleep', {enabled: ${!svc.auto_sleep_enabled}})">
                  ${svc.auto_sleep_enabled ? "Pause Auto-Sleep" : "Resume Auto-Sleep"}
                </button>
              </div>
            </div>
          `;
        }).join("");

        const evs = data.events || [];
        document.getElementById("events").innerHTML = evs.map(e => `
          <div class="ev ev-${esc(e.level)}">
            <span class="ev-ts">${esc(fmtTime(e.ts))}</span>
            <span class="ev-svc">[${esc(e.service)}]</span>
            <span class="ev-msg">${esc(e.message)}</span>
          </div>
        `).join("") || '<div class="detail">No events yet.</div>';
      } catch (err) {
        document.getElementById("summary").textContent = "Connection error — retrying…";
      }
    }
    refresh();
    setInterval(refresh, 2500);
  </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Coordinator & Dashboard Server
# ---------------------------------------------------------------------------


class WakeProxyCoordinator:
    def __init__(
        self,
        services_cfg: list[ServiceConfig],
        docker_host: str = DOCKER_HOST,
        data_dir: Path = DATA_DIR,
        dashboard_host: str = DASHBOARD_HOST,
        dashboard_port: int = DASHBOARD_PORT,
        poll_interval_sec: float = 10.0,
    ) -> None:
        self.docker = DockerClient(docker_host)
        self.events = EventLog()
        self.data_dir = data_dir
        self.dashboard_host = dashboard_host
        self.dashboard_port = dashboard_port
        self.poll_interval_sec = poll_interval_sec

        self._http_client: aiohttp.ClientSession | None = None
        self.services: dict[str, ManagedService] = {}
        self._services_cfg = services_cfg
        self._dash_runner: web.AppRunner | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._stopped = asyncio.Event()

    async def start(self) -> None:
        await self.docker.start()
        connector = aiohttp.TCPConnector(limit=128)
        self._http_client = aiohttp.ClientSession(connector=connector)

        for cfg in self._services_cfg:
            svc = ManagedService(
                cfg=cfg,
                docker=self.docker,
                http_client=self._http_client,
                events=self.events,
                data_dir=self.data_dir,
            )
            self.services[cfg.name] = svc
            await svc.sync_initial_state()
            await svc.start_listener()

        await self._start_dashboard()
        self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    async def stop(self) -> None:
        self._stopped.set()
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watchdog_task
        for svc in self.services.values():
            await svc.stop_listener()
        if self._dash_runner is not None:
            await self._dash_runner.cleanup()
            self._dash_runner = None
        if self._http_client is not None and not self._http_client.closed:
            await self._http_client.close()
        await self.docker.close()

    async def _watchdog_loop(self) -> None:
        while not self._stopped.is_set():
            try:
                await asyncio.sleep(self.poll_interval_sec)
                for svc in self.services.values():
                    try:
                        await svc.poll_idle_tick()
                    except Exception as exc:
                        log.warning("[%s] Watchdog error: %s", svc.cfg.name, exc)
            except asyncio.CancelledError:
                break

    async def _start_dashboard(self) -> None:
        if self.dashboard_port <= 0:
            return
        app = web.Application()
        app.router.add_get("/", self._dash_index)
        app.router.add_get("/healthz", self._dash_healthz)
        app.router.add_get("/api/status", self._dash_status)
        app.router.add_post("/api/services/{name}/wake", self._dash_wake)
        app.router.add_post("/api/services/{name}/sleep", self._dash_sleep)
        app.router.add_post("/api/services/{name}/auto-sleep", self._dash_auto_sleep)
        self._dash_runner = web.AppRunner(app, access_log=None)
        await self._dash_runner.setup()
        site = web.TCPSite(self._dash_runner, self.dashboard_host, self.dashboard_port)
        await site.start()
        log.info(
            "Dashboard listening on http://%s:%d",
            self.dashboard_host,
            self.dashboard_port,
        )

    async def _dash_index(self, request: web.Request) -> web.Response:
        return web.Response(text=DASHBOARD_HTML, content_type="text/html")

    async def _dash_healthz(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def _dash_status(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "services": [svc.snapshot() for svc in self.services.values()],
                "events": self.events.recent(50),
            }
        )

    async def _dash_wake(self, request: web.Request) -> web.Response:
        svc = self.services.get(request.match_info["name"])
        if not svc:
            return web.json_response({"error": "Unknown service"}, status=404)
        svc.start_wake_background(reason="dashboard")
        return web.json_response({"ok": True, "service": svc.snapshot()})

    async def _dash_sleep(self, request: web.Request) -> web.Response:
        svc = self.services.get(request.match_info["name"])
        if not svc:
            return web.json_response({"error": "Unknown service"}, status=404)
        stopped = await svc.sleep_now(reason="dashboard")
        return web.json_response({"ok": stopped, "service": svc.snapshot()})

    async def _dash_auto_sleep(self, request: web.Request) -> web.Response:
        svc = self.services.get(request.match_info["name"])
        if not svc:
            return web.json_response({"error": "Unknown service"}, status=404)
        try:
            body = await request.json()
        except Exception:
            body = {}
        enabled = bool(body.get("enabled", not svc.auto_sleep_enabled))
        svc.auto_sleep_enabled = enabled
        if enabled:
            svc.touch_activity()
        self.events.add(
            svc.cfg.name,
            f"Auto-sleep {'enabled' if enabled else 'paused'} via dashboard",
        )
        return web.json_response({"ok": True, "service": svc.snapshot()})


async def run_main() -> None:
    raw = ensure_config_file(CONFIG_PATH)
    dash_cfg = raw.get("dashboard") or {}
    dash_host = os.environ.get("DASHBOARD_HOST", str(dash_cfg.get("host", "0.0.0.0")))
    dash_port = int(os.environ.get("DASHBOARD_PORT", str(dash_cfg.get("port", 3083))))

    services_raw = raw.get("services") or []
    services_cfg = [ServiceConfig.from_dict(item) for item in services_raw]
    if not services_cfg:
        raise RuntimeError(f"No services defined in {CONFIG_PATH}")

    coord = WakeProxyCoordinator(
        services_cfg=services_cfg,
        docker_host=DOCKER_HOST,
        data_dir=DATA_DIR,
        dashboard_host=dash_host,
        dashboard_port=dash_port,
    )
    await coord.start()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    try:
        await stop_event.wait()
    finally:
        log.info("Shutting down AI Wake Proxy…")
        await coord.stop()


if __name__ == "__main__":
    asyncio.run(run_main())
