"""Parakeet TDT through onnx-asr: models loaded once per worker, then VAD-segmented, word-timed transcription.

The transcription call is the pipeline's: `model.with_vad(silero).with_timestamps().recognize(wav)` with onnx-asr's
default VAD options. Silero cuts the audio into speech segments of at most 20 s, in the pauses, so a 3 h file needs no
more GPU memory than a short one. Only speech running past 20 s with no 100 ms pause is force-cut (padded by 30 ms each
side), where a word can be cut or doubled, exactly as in the pipeline. Token timestamps are relative to
their segment; `tokens_to_words` makes words with absolute times exactly as the pipeline does.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import errors as E
from .config import ASR_MODELS, REGISTRY, VAD_MODEL, ModelSpec, Settings
from .errors import WorkerError

log = logging.getLogger("parakeet.engine")

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"
WARMUP_SAMPLES = 16_000  # one second of silence at 16 kHz
LAST_WORD_MAX_S = 1.0  # the last word of a segment ends at most this long after it starts (pipeline value)


def tokens_to_words(
    tokens: list[str], timestamps: list[float], seg_start: float, seg_end: float
) -> list[dict[str, Any]]:
    """Merge sub-word tokens (times relative to the segment) into words with absolute start/end in seconds.

    Same rules as the pipeline: a piece starting with '▁' or ' ' begins a word; a bare boundary token makes the
    next piece begin a word (it would otherwise glue on, e.g. "bringZane,"); a word ends where the next begins, and
    a segment's last word ends at most LAST_WORD_MAX_S later, inside the segment; every word lasts at least 10 ms.
    """
    starts: list[float] = []
    texts: list[str] = []
    boundary = False
    for tok, ts in zip(tokens, timestamps, strict=False):
        begins = tok.startswith(("▁", " ")) or not texts or boundary
        piece = tok.replace("▁", "").strip()
        if not piece:
            boundary = boundary or begins
            continue
        boundary = False
        if begins:
            starts.append(seg_start + ts)
            texts.append(piece)
        else:
            texts[-1] += piece
    words = []
    for i, (s, t) in enumerate(zip(starts, texts, strict=True)):
        end = starts[i + 1] if i + 1 < len(starts) else min(seg_end, s + LAST_WORD_MAX_S)
        words.append({"text": t, "start_s": round(s, 3), "end_s": round(max(end, s + 0.01), 3)})
    return words


@dataclass
class LoadedModel:
    spec: ModelSpec
    pipeline: Any  # onnx-asr TimestampedSegmentResultsAsrAdapter
    provider: str
    load_s: float


class Engine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._models: dict[str, LoadedModel] = {}
        self._vad: Any = None
        self._lock = threading.Lock()
        self._dlls_loaded = False

    # -- loading ---------------------------------------------------------------------------------------------
    def _providers(self) -> list[Any]:
        if self.settings.device == "cpu":
            return [CPU]
        return [
            (
                CUDA,
                {
                    "device_id": 0,
                    "cudnn_conv_algo_search": self.settings.cudnn_conv_algo_search,
                    "arena_extend_strategy": "kSameAsRequested",
                },
            ),
            CPU,
        ]

    def _prepare_runtime(self) -> None:
        if self._dlls_loaded:
            return
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        if self.settings.device == "cuda":
            if CUDA not in ort.get_available_providers():
                raise RuntimeError(f"onnxruntime {ort.__version__} has no CUDA provider (onnxruntime-gpu missing?)")
            # The CUDA/cuDNN libraries come from the nvidia-*-cu12 wheels; load them before the first session.
            ort.preload_dlls(cuda=True, cudnn=True, msvc=False)
        self._dlls_loaded = True

    def _load_vad(self) -> Any:
        if self._vad is None:
            import onnx_asr

            spec = REGISTRY[VAD_MODEL]
            # Silero runs one tiny step per 32 ms frame: cheaper on CPU than as thousands of GPU launches.
            self._vad = onnx_asr.load_vad(spec.onnx_asr_name, spec.path(self.settings.models_dir), providers=[CPU])
        return self._vad

    def is_loaded(self, name: str) -> bool:
        return name in self._models

    def load(self, name: str) -> LoadedModel:
        """The model, loaded on first use and kept for the worker's lifetime."""
        with self._lock:
            if name in self._models:
                return self._models[name]
            spec = ASR_MODELS[name]
            path = spec.path(self.settings.models_dir)
            if not path.is_dir():
                raise WorkerError(E.UNSUPPORTED_MODEL, f"{name} is not baked into this image")
            t0 = time.perf_counter()
            self._prepare_runtime()
            import onnx_asr

            base = onnx_asr.load_model(spec.onnx_asr_name, path, providers=self._providers())
            provider = self._active_provider(base)
            if self.settings.device == "cuda" and provider != CUDA:
                raise RuntimeError(f"{name} loaded on {provider}, not CUDA: refusing to bill GPU time for CPU work")
            base.recognize(np.zeros(WARMUP_SAMPLES, dtype=np.float32))  # warm-up: CUDA kernels, cuDNN, arena
            pipeline = base.with_vad(self._load_vad(), batch_size=self.settings.vad_batch_size).with_timestamps()
            loaded = LoadedModel(spec, pipeline, provider, round(time.perf_counter() - t0, 3))
            self._models[name] = loaded
            log.info("loaded %s @ %s on %s in %.1f s", name, spec.revision[:12], provider, loaded.load_s)
            return loaded

    @staticmethod
    def _active_provider(base: Any) -> str:
        """The provider onnxruntime actually chose for the encoder (it may silently fall back to CPU)."""
        session = getattr(getattr(base, "asr", None), "_encoder", None)
        if session is None:
            return "unknown"
        return session.get_providers()[0]

    # -- transcription ---------------------------------------------------------------------------------------
    def transcribe(self, model: LoadedModel, wav: Path, word_timestamps: bool) -> dict[str, Any]:
        texts: list[str] = []
        words: list[dict[str, Any]] = []
        vad: list[list[float]] = []
        try:
            for seg in model.pipeline.recognize(str(wav)):
                start, end = float(seg.start), float(seg.end)
                vad.append([round(start, 3), round(end, 3)])
                if seg.text and seg.text.strip():
                    texts.append(seg.text.strip())
                if word_timestamps:
                    words += tokens_to_words(list(seg.tokens or []), list(seg.timestamps or []), start, end)
        except WorkerError:
            raise
        except Exception as exc:  # onnxruntime errors (e.g. CUDA out of memory)
            log.exception("transcription failed")
            raise WorkerError(E.TRANSCRIBE_FAILED, f"{type(exc).__name__}: {str(exc)[:300]}") from None
        out: dict[str, Any] = {"text": " ".join(texts), "vad": vad}
        if word_timestamps:
            out["words"] = words
        return out
