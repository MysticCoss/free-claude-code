"""Bun sidecar transport for OpenCode Zen's free-tier wire gate.

Zen's free models are served only to clients whose TLS ClientHello matches
the official app (Bun/BoringSSL). Python's OpenSSL stack is refused even with
byte-identical headers and body, so FCC forwards free-tier requests through a
tiny local reverse proxy executed by a pinned Bun runtime. The proxy speaks
plain HTTP to the OpenAI SDK and HTTPS (via Bun's fetch) to ``opencode.ai``.

The Bun build is pinned to the version the official CLI ships (1.3.14) and
checked against the release's SHA-256 before it is executed. Set
``FCC_OPENCODE_BUN`` to reuse an existing binary, or
``FCC_OPENCODE_BUN_CACHE`` to relocate the download cache.
"""

import asyncio
import contextlib
import hashlib
import os
import platform
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from loguru import logger

from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.providers.base import ProviderConfig

BUN_VERSION = "1.3.14"
_RELEASE = f"https://github.com/oven-sh/bun/releases/download/bun-v{BUN_VERSION}"
_READY_PREFIX = "FCC_OPENCODE_PORT="
_STARTUP_TIMEOUT_S = 60.0
_DOWNLOAD_CHUNK = 1024 * 1024

# (asset, member inside the zip, sha256 of the zip) from SHASUMS256.txt.
_ASSETS: dict[tuple[str, str], tuple[str, str, str]] = {
    ("win32", "x86_64"): (
        "bun-windows-x64.zip",
        "bun-windows-x64/bun.exe",
        "0a0620930b6675d7ba440e81f4e0e00d3cfbe096c4b140d3fff02205e9e18922",
    ),
    ("win32", "aarch64"): (
        "bun-windows-aarch64.zip",
        "bun-windows-aarch64/bun.exe",
        "89841f5a57f2348b67ec0839b718f4bf4ea7d07c371c9ba4b77b6c790f918953",
    ),
    ("darwin", "x86_64"): (
        "bun-darwin-x64.zip",
        "bun-darwin-x64/bun",
        "4183df3374623e5bab315c547cfa0974533cd457d86b73b639f7a87974cd6633",
    ),
    ("darwin", "aarch64"): (
        "bun-darwin-aarch64.zip",
        "bun-darwin-aarch64/bun",
        "d8b96221828ad6f97ac7ac0ab7e95872341af763001e8803e8267652c2652620",
    ),
    ("linux", "x86_64"): (
        "bun-linux-x64.zip",
        "bun-linux-x64/bun",
        "951ee2aee855f08595aeec6225226a298d3fea83a3dcd6465c09cbccdf7e848f",
    ),
    ("linux", "aarch64"): (
        "bun-linux-aarch64.zip",
        "bun-linux-aarch64/bun",
        "a27ffb63a8310375836e0d6f668ae17fa8d8d18b88c37c821c65331973a19a3b",
    ),
}

_PROXY_SCRIPT = r"""
const upstream = process.env.FCC_OPENCODE_UPSTREAM ?? "https://opencode.ai";
const port = Number(process.env.FCC_OPENCODE_PORT ?? "0");
const DROP_REQUEST = new Set([
  "host",
  "connection",
  "content-length",
  "transfer-encoding",
  "keep-alive",
  "proxy-connection",
]);
const DROP_RESPONSE = new Set([
  "content-encoding",
  "content-length",
  "transfer-encoding",
  "connection",
  "keep-alive",
]);

const server = Bun.serve({
  hostname: "127.0.0.1",
  port,
  idleTimeout: 0,
  async fetch(req) {
    const url = new URL(req.url);
    const headers = new Headers();
    for (const [name, value] of req.headers) {
      if (!DROP_REQUEST.has(name.toLowerCase())) headers.set(name, value);
    }
    const init = { method: req.method, headers, redirect: "manual" };
    if (req.method !== "GET" && req.method !== "HEAD") {
      init.body = await req.arrayBuffer();
    }
    let response;
    try {
      response = await fetch(upstream + url.pathname + url.search, init);
    } catch (error) {
      return Response.json(
        { error: { type: "fcc_bun_proxy_error", message: String(error) } },
        { status: 502 },
      );
    }
    const outHeaders = new Headers();
    for (const [name, value] of response.headers) {
      if (!DROP_RESPONSE.has(name.toLowerCase())) outHeaders.set(name, value);
    }
    return new Response(response.body, {
      status: response.status,
      statusText: response.statusText,
      headers: outHeaders,
    });
  },
});

console.log(`FCC_OPENCODE_PORT=${server.port}`);
"""


def _cache_root() -> Path:
    override = os.environ.get("FCC_OPENCODE_BUN_CACHE")
    if override not in (None, ""):
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        return base / "fcc" / "bun"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "fcc" / "bun"
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "fcc" / "bun"


def _platform_key() -> tuple[str, str]:
    machine = platform.machine().lower()
    machine = {
        "amd64": "x86_64",
        "x64": "x86_64",
        "arm64": "aarch64",
    }.get(machine, machine)
    system = "win32" if sys.platform == "win32" else sys.platform
    return system, machine


def _asset_for_platform() -> tuple[str, str, str]:
    key = _platform_key()
    asset = _ASSETS.get(key)
    if asset is None:
        system, machine = key
        raise ApplicationUnavailableError(
            "OpenCode free models need the Bun transport, but no pinned Bun "
            f"build exists for {system}/{machine}. Set FCC_OPENCODE_BUN to a "
            "Bun 1.3+ executable."
        )
    return asset


class OpenCodeBunTransport:
    """Lazily start one local Bun reverse proxy for OpenCode free models."""

    def __init__(self, config: ProviderConfig, *, base_url: str) -> None:
        self._config = config
        parsed = urlsplit(base_url)
        self._upstream = f"{parsed.scheme}://{parsed.netloc}"
        # The SDK appends ``/chat/completions`` to this base, and the proxy
        # forwards the full path, so a custom base URL keeps working.
        self._path_prefix = parsed.path.rstrip("/")
        self._base_url: str | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    async def ensure_base_url(self) -> str:
        """Start the sidecar once and return its OpenAI-compatible base URL."""
        if self._base_url is not None:
            return self._base_url
        async with self._lock:
            if self._base_url is not None:
                return self._base_url
            bun = await self._ensure_bun()
            script = self._write_proxy_script()
            port = await self._spawn(bun, script)
            self._base_url = f"http://127.0.0.1:{port}{self._path_prefix}"
            return self._base_url

    async def cleanup(self) -> None:
        process = self._process
        self._process = None
        self._base_url = None
        if process is not None and process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=5.0)
            except TimeoutError:
                process.kill()
                await process.wait()
        task = self._stderr_task
        self._stderr_task = None
        if task is not None:
            _ = task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _ensure_bun(self) -> Path:
        override = os.environ.get("FCC_OPENCODE_BUN")
        if override not in (None, ""):
            path = Path(override).expanduser()
            if not path.is_file():
                raise ApplicationUnavailableError(
                    f"FCC_OPENCODE_BUN points to a missing file: {path}"
                )
            return path
        # Always use the pinned build: the gate keys off Bun 1.3.14's
        # BoringSSL ClientHello, so an arbitrary `bun` on PATH may not match.
        asset, member, digest = _asset_for_platform()
        target = _cache_root() / BUN_VERSION / Path(member).name
        if target.is_file():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        archive = await self._download(asset, digest, target.parent)
        try:
            await asyncio.to_thread(_extract_member, archive, member, target)
        finally:
            archive.unlink(missing_ok=True)
        logger.info("OpenCode free models: Bun {} installed at {}", BUN_VERSION, target)
        return target

    async def _download(self, asset: str, digest: str, directory: Path) -> Path:
        logger.info(
            "OpenCode free models: downloading Bun {} ({}); this happens once",
            BUN_VERSION,
            asset,
        )
        timeout = httpx.Timeout(
            max(self._config.http_read_timeout, 60.0),
            connect=self._config.http_connect_timeout,
            read=max(self._config.http_read_timeout, 60.0),
            write=self._config.http_write_timeout,
        )
        handle, name = tempfile.mkstemp(prefix="bun-", suffix=".zip", dir=directory)
        os.close(handle)
        path = Path(name)
        hasher = hashlib.sha256()
        try:
            with path.open("wb") as archive:
                async with (
                    httpx.AsyncClient(
                        proxy=self._config.proxy,
                        timeout=timeout,
                        follow_redirects=True,
                    ) as client,
                    client.stream("GET", f"{_RELEASE}/{asset}") as response,
                ):
                    _ = response.raise_for_status()
                    async for chunk in response.aiter_bytes(_DOWNLOAD_CHUNK):
                        _ = archive.write(chunk)
                        hasher.update(chunk)
        except Exception as exc:
            path.unlink(missing_ok=True)
            raise ApplicationUnavailableError(
                f"Could not download the Bun runtime for OpenCode free models: {exc}"
            ) from exc
        actual = hasher.hexdigest()
        if actual != digest:
            path.unlink(missing_ok=True)
            raise ApplicationUnavailableError(
                "The downloaded Bun runtime failed SHA-256 verification "
                f"(expected {digest}, got {actual})."
            )
        return path

    def _write_proxy_script(self) -> Path:
        path = _cache_root() / BUN_VERSION / "free-tier-proxy.mjs"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.read_text(encoding="utf-8") != _PROXY_SCRIPT:
            _ = path.write_text(_PROXY_SCRIPT, encoding="utf-8", newline="\n")
        return path

    async def _spawn(self, bun: Path, script: Path) -> int:
        env = os.environ.copy()
        env["FCC_OPENCODE_PORT"] = "0"
        env["FCC_OPENCODE_UPSTREAM"] = self._upstream
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
            if self._config.proxy not in (None, ""):
                if name != "NO_PROXY":
                    env[name] = self._config.proxy
            else:
                _ = env.pop(name, None)
        try:
            process = await asyncio.create_subprocess_exec(
                str(bun),
                "run",
                str(script),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
        except OSError as exc:
            raise ApplicationUnavailableError(
                f"Could not start the Bun runtime at {bun}: {exc}"
            ) from exc
        deadline = time.monotonic() + _STARTUP_TIMEOUT_S
        assert process.stdout is not None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                await self._stop(process)
                raise ApplicationUnavailableError(
                    "The OpenCode free-tier Bun sidecar did not become ready in time."
                )
            try:
                line = await asyncio.wait_for(process.stdout.readline(), remaining)
            except TimeoutError:
                await self._stop(process)
                raise ApplicationUnavailableError(
                    "The OpenCode free-tier Bun sidecar did not become ready in time."
                ) from None
            if len(line) == 0:
                error = await self._stderr_text(process)
                await self._stop(process)
                raise ApplicationUnavailableError(
                    "The OpenCode free-tier Bun sidecar exited during startup"
                    + (f": {error}" if error != "" else ".")
                )
            text = line.decode("utf-8", "replace").strip()
            if text.startswith(_READY_PREFIX):
                port_text = text[len(_READY_PREFIX) :]
                try:
                    port = int(port_text)
                except ValueError:
                    await self._stop(process)
                    raise ApplicationUnavailableError(
                        f"The Bun sidecar reported an invalid port: {port_text!r}"
                    ) from None
                self._process = process
                if process.stderr is not None:
                    self._stderr_task = asyncio.create_task(
                        _drain_stderr(process.stderr)
                    )
                logger.info(
                    "OpenCode free models: Bun sidecar ready on 127.0.0.1:{}", port
                )
                return port

    async def _stop(self, process: asyncio.subprocess.Process) -> None:
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=5.0)
            except TimeoutError:
                process.kill()
                await process.wait()

    @staticmethod
    async def _stderr_text(process: asyncio.subprocess.Process) -> str:
        if process.stderr is None:
            return ""
        try:
            data = await asyncio.wait_for(process.stderr.read(), timeout=2.0)
        except TimeoutError:
            return ""
        return data.decode("utf-8", "replace").strip()


def _extract_member(archive: Path, member: str, target: Path) -> None:
    with (
        zipfile.ZipFile(archive) as bundle,
        bundle.open(member) as source,
    ):
        temporary = target.with_suffix(target.suffix + ".tmp")
        with temporary.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        if sys.platform != "win32":
            temporary.chmod(0o755)
        _ = temporary.replace(target)


async def _drain_stderr(stream: asyncio.StreamReader) -> None:
    try:
        while len(line := await stream.readline()) > 0:
            logger.debug(
                "OpenCode Bun sidecar: {}", line.decode("utf-8", "replace").rstrip()
            )
    except asyncio.CancelledError:
        raise
