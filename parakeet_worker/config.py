"""Settings, read once from the environment, and the model registry (models.json)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "parakeet-tdt-0.6b-v2"
VAD_MODEL = "silero-vad"


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return default if not raw else raw in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    onnx_asr_name: str
    repo: str
    revision: str
    default_language: str | None

    def path(self, models_dir: Path) -> Path:
        return models_dir / self.name


@dataclass(frozen=True)
class Settings:
    models_dir: Path
    device: str  # "cuda" (fail unless CUDA is really used) or "cpu"
    preload_models: tuple[str, ...]
    cudnn_conv_algo_search: str
    vad_batch_size: int
    max_duration_s: float
    max_download_bytes: int
    max_base64_bytes: int
    download_connect_timeout_s: float
    download_read_timeout_s: float
    download_total_timeout_s: float
    decode_timeout_s: float
    allow_private_urls: bool
    work_dir: str | None
    log_level: str

    @staticmethod
    def from_env() -> Settings:
        device = os.environ.get("DEVICE", "cuda").strip().lower()
        if device not in ("cuda", "cpu"):
            raise ValueError(f"DEVICE must be 'cuda' or 'cpu', not {device!r}")
        preload = os.environ.get("PRELOAD_MODELS", DEFAULT_MODEL)
        return Settings(
            models_dir=Path(os.environ.get("MODELS_DIR", "/models")),
            device=device,
            preload_models=tuple(m.strip() for m in preload.split(",") if m.strip()),
            cudnn_conv_algo_search=os.environ.get("CUDNN_CONV_ALGO_SEARCH", "HEURISTIC").strip().upper(),
            vad_batch_size=_int("VAD_BATCH_SIZE", 8),
            max_duration_s=_float("MAX_DURATION_S", 4 * 3600),
            max_download_bytes=_int("MAX_DOWNLOAD_BYTES", 2 * 1024**3),
            # RunPod caps a request body at 10 MB (/run) and 20 MB (/runsync); base64 adds a third.
            max_base64_bytes=_int("MAX_BASE64_BYTES", 14 * 1000**2),
            download_connect_timeout_s=_float("DOWNLOAD_CONNECT_TIMEOUT_S", 10),
            download_read_timeout_s=_float("DOWNLOAD_READ_TIMEOUT_S", 60),
            download_total_timeout_s=_float("DOWNLOAD_TIMEOUT_S", 600),
            decode_timeout_s=_float("DECODE_TIMEOUT_S", 900),
            allow_private_urls=_bool("ALLOW_PRIVATE_URLS", False),
            work_dir=os.environ.get("WORK_DIR") or None,
            log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        )


def load_registry(path: Path | None = None) -> dict[str, ModelSpec]:
    raw = json.loads((path or ROOT / "models.json").read_text())
    return {
        name: ModelSpec(name, s["onnx_asr_name"], s["repo"], s["revision"], s.get("default_language"))
        for name, s in raw.items()
    }


REGISTRY = load_registry()
ASR_MODELS = {name: spec for name, spec in REGISTRY.items() if name != VAD_MODEL}
# Names a request may use: our short ids, plus the onnx-asr names the pipeline uses.
MODEL_ALIASES = {**{n: n for n in ASR_MODELS}, **{s.onnx_asr_name: n for n, s in ASR_MODELS.items()}}
