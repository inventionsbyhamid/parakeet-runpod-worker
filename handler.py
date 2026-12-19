"""RunPod serverless handler: Parakeet TDT speech-to-text on GPU with word timestamps.

Input (job["input"]):
    audio_url        https URL (e.g. a presigned S3/R2 GET URL), or
    audio_base64     the file itself, base64 (small files only: RunPod caps request bodies at 10/20 MB)
    model            "parakeet-tdt-0.6b-v2" (English, default) | "parakeet-tdt-0.6b-v3" (25 European languages)
    language         optional label echoed in the output (the models detect nothing from it)
    word_timestamps  default true

Local test:  python handler.py --test_input '{"input": {"audio_url": "https://..."}}'
"""

from __future__ import annotations

import logging
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

from parakeet_worker import audio
from parakeet_worker import errors as E
from parakeet_worker.config import ASR_MODELS, DEFAULT_MODEL, MODEL_ALIASES, Settings
from parakeet_worker.engine import Engine
from parakeet_worker.errors import WorkerError

SETTINGS = Settings.from_env()
logging.basicConfig(
    level=SETTINGS.log_level, stream=sys.stdout, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("parakeet")

# `timestamps` is an alias of `word_timestamps` (the input other Parakeet workers take); `source_id` is echoed back.
ALLOWED_KEYS = {"audio_url", "audio_base64", "model", "language", "word_timestamps", "timestamps", "source_id"}
MAX_SOURCE_ID = 200
LANGUAGE_RE = re.compile(r"^[A-Za-z]{2,3}([-_][A-Za-z0-9]{2,8})?$")

_boot = time.perf_counter()
ENGINE = Engine(SETTINGS)
for _name in SETTINGS.preload_models:
    ENGINE.load(MODEL_ALIASES.get(_name, _name))  # fail the worker at start, not on the first job
STARTUP_S = round(time.perf_counter() - _boot, 3)
_served = 0


def _parse(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise WorkerError(E.INVALID_INPUT, "input must be an object")
    unknown = sorted(set(raw) - ALLOWED_KEYS)
    if unknown:
        raise WorkerError(E.INVALID_INPUT, f"unknown input keys: {', '.join(unknown)}")
    has_url, has_b64 = raw.get("audio_url") is not None, raw.get("audio_base64") is not None
    if has_url == has_b64:
        raise WorkerError(E.INVALID_INPUT, "give exactly one of audio_url or audio_base64")
    if has_url and (not isinstance(raw["audio_url"], str) or not raw["audio_url"].strip()):
        raise WorkerError(E.INVALID_INPUT, "audio_url must be a string")
    model = raw.get("model") or DEFAULT_MODEL
    if not isinstance(model, str) or model not in MODEL_ALIASES:
        raise WorkerError(E.UNSUPPORTED_MODEL, f"model must be one of: {', '.join(ASR_MODELS)}")
    language = raw.get("language")
    if language is not None and (not isinstance(language, str) or not LANGUAGE_RE.match(language)):
        raise WorkerError(E.INVALID_INPUT, "language must be a language code such as 'en' or 'pt-BR'")
    flags = [raw[k] for k in ("word_timestamps", "timestamps") if raw.get(k) is not None]
    if any(not isinstance(f, bool) for f in flags):
        raise WorkerError(E.INVALID_INPUT, "word_timestamps must be true or false")
    if len(set(flags)) > 1:
        raise WorkerError(E.INVALID_INPUT, "word_timestamps and timestamps disagree")
    source_id = raw.get("source_id", "audio")
    if not isinstance(source_id, str) or not source_id or len(source_id) > MAX_SOURCE_ID:
        raise WorkerError(E.INVALID_INPUT, f"source_id must be a string of 1-{MAX_SOURCE_ID} characters")
    return {
        "source_id": source_id,
        "url": raw.get("audio_url"),
        "b64": raw.get("audio_base64"),
        "model": MODEL_ALIASES[model],
        "language": language,
        "word_timestamps": flags[0] if flags else True,
    }


def _run(job_input: Any) -> dict[str, Any]:
    global _served
    t_start = time.perf_counter()
    req = _parse(job_input)
    cold = _served == 0
    _served += 1

    loaded_before = ENGINE.is_loaded(req["model"])
    model = ENGINE.load(req["model"])
    model_load_s = 0.0 if loaded_before else model.load_s

    with tempfile.TemporaryDirectory(prefix="job-", dir=SETTINGS.work_dir) as tmp:
        src, wav = Path(tmp) / "input", Path(tmp) / "audio.wav"
        t0 = time.perf_counter()
        if req["url"] is not None:
            size = audio.download(req["url"], src, SETTINGS)
            source = f"url host={audio.safe_host(req['url'])}"
        else:
            size = audio.write_base64(req["b64"], src, SETTINGS)
            source = "base64"
        t1 = time.perf_counter()
        audio.probe(src, SETTINGS)
        duration = audio.to_wav(src, wav, SETTINGS)
        src.unlink(missing_ok=True)  # free the disk before the long step
        t2 = time.perf_counter()
        result = ENGINE.transcribe(model, wav, req["word_timestamps"]) if duration > 0 else {"text": "", "vad": []}
        if duration <= 0 and req["word_timestamps"]:
            result["words"] = []
        t3 = time.perf_counter()

    transcribe_s = t3 - t2
    timings = {  # seconds
        "download": round(t1 - t0, 3),
        "decode": round(t2 - t1, 3),
        "transcribe": round(transcribe_s, 3),
        "model_load": round(model_load_s, 3),
        "worker_startup": STARTUP_S if cold else 0.0,
        "total": round(time.perf_counter() - t_start, 3),
    }
    # audio seconds handled per second of transcription (higher is faster)
    rtf = round(duration / transcribe_s, 1) if transcribe_s > 0 and duration > 0 else None
    log.info(
        "done model=%s source=%s bytes=%d audio_s=%.1f words=%d rtf=%s cold=%s timing_s=%s",
        req["model"],
        source,
        size,
        duration,
        len(result.get("words", [])),
        rtf,
        cold,
        timings,
    )
    # source_id, model, words and vad have the shape of the original pipeline's Transcript record.
    return {
        "source_id": req["source_id"],
        "model": model.spec.onnx_asr_name,
        "model_revision": model.spec.revision,
        "language": req["language"] or model.spec.default_language,
        "duration_s": round(duration, 3),
        **result,
        "provider": model.provider,
        "timing_s": timings,
        "realtime_factor": rtf,
        "cold_start": cold,
    }


def handler(job: dict[str, Any]) -> dict[str, Any]:
    try:
        return _run(job.get("input"))
    except WorkerError as err:
        log.warning("job failed: %s", err)
        return {"error": str(err)}
    except Exception as exc:  # noqa: BLE001 - never let RunPod echo a traceback that could hold a URL
        # frames only: the exception's message could hold a presigned URL
        log.error("job failed: internal %s\n%s", type(exc).__name__, "".join(traceback.format_tb(exc.__traceback__)))
        return {"error": f"{E.INTERNAL}: {type(exc).__name__}"}


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
