"""Getting the audio: download (https only) or base64, probe, and decode to 16 kHz mono PCM wav.

The decode matches the pipeline this worker serves: first audio stream, mono, `aresample=16000:first_pts=0`,
pcm_s16le. ffmpeg reads only local files, never a URL.
"""

from __future__ import annotations

import base64
import binascii
import ipaddress
import json
import socket
import subprocess
import time
import wave
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests

from . import errors as E
from .config import Settings
from .errors import WorkerError

SAMPLE_RATE = 16_000
MAX_REDIRECTS = 5
CHUNK = 1024 * 1024
REDIRECTS = (301, 302, 303, 307, 308)


def safe_host(url: str) -> str:
    """The URL's host only, for logs and errors (never the path or query string)."""
    try:
        return urlsplit(url).hostname or "?"
    except ValueError:
        return "?"


def _check_url(url: str, settings: Settings) -> None:
    try:
        parts = urlsplit(url)
    except ValueError:
        raise WorkerError(E.INVALID_INPUT, "audio_url is not a valid URL") from None
    if parts.scheme != "https":
        raise WorkerError(E.URL_NOT_ALLOWED, "audio_url must be an https URL")
    if not parts.hostname:
        raise WorkerError(E.INVALID_INPUT, "audio_url has no host")
    if settings.allow_private_urls:
        return
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise WorkerError(E.DOWNLOAD_FAILED, f"cannot resolve host {parts.hostname}") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise WorkerError(E.URL_NOT_ALLOWED, f"host {parts.hostname} resolves to a non-public address")


def download(url: str, dest: Path, settings: Settings) -> int:
    """Stream `url` to `dest`; return the byte count. Each redirect hop must stay https and public."""
    deadline = time.monotonic() + settings.download_total_timeout_s
    timeout = (settings.download_connect_timeout_s, settings.download_read_timeout_s)
    current = url
    with requests.Session() as session:
        for _ in range(MAX_REDIRECTS + 1):
            _check_url(current, settings)
            host = safe_host(current)
            try:
                resp = session.get(current, stream=True, timeout=timeout, allow_redirects=False)
            except requests.Timeout:
                raise WorkerError(E.DOWNLOAD_TIMEOUT, f"no response from {host}") from None
            except requests.RequestException as exc:  # str(exc) holds the full URL: never use it
                raise WorkerError(E.DOWNLOAD_FAILED, f"{type(exc).__name__} from {host}") from None
            with resp:
                if resp.status_code in REDIRECTS and "Location" in resp.headers:
                    current = urljoin(current, resp.headers["Location"])
                    continue
                if resp.status_code != 200:
                    raise WorkerError(E.DOWNLOAD_FAILED, f"HTTP {resp.status_code} from {host}")
                length = resp.headers.get("Content-Length")
                if length and length.isdigit() and int(length) > settings.max_download_bytes:
                    raise WorkerError(
                        E.FILE_TOO_LARGE, f"{int(length)} bytes is over the {settings.max_download_bytes} byte limit"
                    )
                total = 0
                try:
                    with dest.open("wb") as out:
                        for chunk in resp.iter_content(CHUNK):
                            total += len(chunk)
                            if total > settings.max_download_bytes:
                                raise WorkerError(
                                    E.FILE_TOO_LARGE, f"over the {settings.max_download_bytes} byte limit"
                                )
                            if time.monotonic() > deadline:
                                raise WorkerError(
                                    E.DOWNLOAD_TIMEOUT, f"took over {settings.download_total_timeout_s:.0f} s"
                                )
                            out.write(chunk)
                except requests.Timeout:
                    raise WorkerError(E.DOWNLOAD_TIMEOUT, f"read from {host} timed out") from None
                except requests.RequestException as exc:
                    raise WorkerError(E.DOWNLOAD_FAILED, f"{type(exc).__name__} while reading from {host}") from None
                if total == 0:
                    raise WorkerError(E.DOWNLOAD_FAILED, f"empty body from {host}")
                return total
    raise WorkerError(E.DOWNLOAD_FAILED, f"more than {MAX_REDIRECTS} redirects")


def write_base64(data: object, dest: Path, settings: Settings) -> int:
    if not isinstance(data, str) or not data:
        raise WorkerError(E.INVALID_INPUT, "audio_base64 must be a non-empty string")
    if data.startswith("data:") and "," in data:  # a data: URL
        data = data.split(",", 1)[1]
    data = "".join(data.split())
    if len(data) * 3 // 4 > settings.max_base64_bytes:
        raise WorkerError(
            E.FILE_TOO_LARGE,
            f"audio_base64 is over the {settings.max_base64_bytes} byte limit; send audio_url for larger files",
        )
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise WorkerError(E.INVALID_INPUT, "audio_base64 is not valid base64") from None
    dest.write_bytes(raw)
    return len(raw)


def _tail(stderr: bytes, *paths: Path) -> str:
    """ffmpeg's last error line, with our temp paths replaced by their file names."""
    text = stderr.decode("utf-8", "replace")
    for p in paths:
        text = text.replace(str(p), p.name)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return (lines[-1] if lines else "no output")[-300:]


def probe(src: Path, settings: Settings) -> float | None:
    """The container's duration in seconds (None if it doesn't say). Fails if there is no audio stream."""
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", str(src)]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        raise WorkerError(E.DECODE_FAILED, "ffprobe timed out") from None
    if out.returncode != 0:
        raise WorkerError(E.DECODE_FAILED, f"not a readable audio or video file ({_tail(out.stderr, src)})")
    info = json.loads(out.stdout or b"{}")
    if not any(s.get("codec_type") == "audio" for s in info.get("streams", [])):
        raise WorkerError(E.NO_AUDIO_STREAM, "the file has no audio stream")
    try:
        duration = float(info.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        return None
    if duration > settings.max_duration_s:
        raise WorkerError(E.AUDIO_TOO_LONG, f"{duration:.0f} s is over the {settings.max_duration_s:.0f} s limit")
    return duration


def to_wav(src: Path, dest: Path, settings: Settings) -> float:
    """Decode to 16 kHz mono s16le wav (the pipeline's filter); return its duration in seconds."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-af",
        f"aresample={SAMPLE_RATE}:first_pts=0",
        "-c:a",
        "pcm_s16le",
        "-t",
        f"{settings.max_duration_s + 1:.0f}",
        "-f",
        "wav",
        str(dest),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=settings.decode_timeout_s, check=False)
    except subprocess.TimeoutExpired:
        raise WorkerError(E.DECODE_FAILED, f"decoding took over {settings.decode_timeout_s:.0f} s") from None
    if out.returncode != 0:
        raise WorkerError(E.DECODE_FAILED, f"ffmpeg could not decode the audio ({_tail(out.stderr, src, dest)})")
    with wave.open(str(dest), "rb") as w:
        duration = w.getnframes() / w.getframerate()
    if duration > settings.max_duration_s:
        raise WorkerError(E.AUDIO_TOO_LONG, f"over the {settings.max_duration_s:.0f} s limit")
    return duration
