"""End-to-end check: the RunPod handler transcribes a short public sample with each baked model.

    python tests/e2e.py <path/to/gettysburg.wav> [model ...]

The sample is gettysburg.wav from runpod-workers/sample-inputs (MIT), about 10 s of the Gettysburg Address.
CI runs this inside the built image on CPU with no network (DEVICE=cpu), so it also proves the models are baked
and load offline. It passes the audio as base64, the way a small file is sent to the endpoint.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())  # the repo root locally, /app in the image

EXPECTED = ["four score", "seven years ago", "our fathers", "new nation", "conceived in liberty"]


def check(model: str, sample: Path) -> None:
    import handler

    job = {
        "id": f"e2e-{model}",
        "input": {"audio_base64": base64.b64encode(sample.read_bytes()).decode(), "model": model},
    }
    out = handler.handler(job)
    assert "error" not in out, f"{model}: handler returned an error: {out['error']}"

    text = re.sub(r"[^a-z ]", "", out["text"].lower())
    missing = [p for p in EXPECTED if p not in text]
    assert not missing, f"{model}: transcript lacks {missing}: {out['text']!r}"

    words, duration = out["words"], out["duration_s"]
    assert 9.0 < duration < 11.0, f"{model}: duration {duration}"
    assert len(words) >= 20, f"{model}: only {len(words)} words"
    assert words[0]["text"].lower().startswith("four"), f"{model}: first word {words[0]}"
    assert words[0]["start_s"] < 1.5, f"{model}: first word starts at {words[0]['start_s']}"
    for a, b in zip(words, words[1:], strict=False):
        assert a["start_s"] <= b["start_s"], f"{model}: words out of order: {a} {b}"
    for w in words:
        assert 0 <= w["start_s"] < w["end_s"] <= duration + 0.5, f"{model}: bad word times {w}"
    assert out["model"] == f"nemo-{model}", f"{model}: model field {out['model']}"
    assert out["vad"] and all(a < b for a, b in out["vad"]), f"{model}: bad vad segments {out['vad']}"
    t = out["timing_s"]
    for key in ("download", "decode", "transcribe", "total"):
        assert isinstance(t[key], (int, float)), f"{model}: timing {key} missing"
    assert isinstance(out["realtime_factor"], (int, float)), f"{model}: realtime_factor missing"
    print(
        json.dumps(
            {
                "model": model,
                "provider": out["provider"],
                "text": out["text"],
                "words": len(words),
                "first_words": words[:3],
                "vad": out["vad"],
                "timing_s": t,
                "realtime_factor": out["realtime_factor"],
            },
            indent=1,
        )
    )


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sample = Path(sys.argv[1])
    models = sys.argv[2:] or ["parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v3"]
    for model in models:
        check(model, sample)
    print(f"e2e ok: {', '.join(models)}")


if __name__ == "__main__":
    main()
