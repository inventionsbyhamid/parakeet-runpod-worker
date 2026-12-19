# parakeet-runpod-worker

A [RunPod serverless](https://docs.runpod.io/serverless/overview) worker that transcribes speech with NVIDIA
**Parakeet TDT 0.6B** on a GPU and returns **word-level timestamps**. It can handle files of several hours.

- **Engine:** [onnx-asr](https://github.com/istupakov/onnx-asr) on onnxruntime-gpu (CUDA 12). There is no PyTorch or NeMo,
  which keeps the image smaller and makes cold starts faster.
- **Models:** both are baked into the image at pinned revisions, so nothing is downloaded at runtime and no network volume is needed.
  - `parakeet-tdt-0.6b-v2`: English, the default.
  - `parakeet-tdt-0.6b-v3`: 25 European languages.
- **Long audio:** Silero VAD splits speech into segments of at most 20 s (onnx-asr's own segmentation with its
  default options). GPU memory stays flat whether a file lasts 10 s or 3 h. Segments are cut in the pauses, so words
  are not split. There is one exception: when speech runs past 20 s with no 100 ms pause, VAD cuts it at 20 s and pads
  both pieces by 30 ms. That cut can land inside a word, which is then cut short or appears twice at the join.
- **Input:** any audio or video container ffmpeg reads (wav, mp3, m4a, aac, ogg, opus, flac, webm, mp4, mov, mkv and others),
  given as an https URL (for example a presigned S3 or R2 GET URL) or as base64.
- **Timings** come back with each job (download, decode, transcribe, realtime factor), so you can measure cost.

Used by Dijmo.

## API

### Request

```json
{
  "input": {
    "audio_url": "https://bucket.example.com/clip.m4a?X-Amz-Signature=...",
    "model": "parakeet-tdt-0.6b-v2",
    "source_id": "clip-42",
    "word_timestamps": true
  }
}
```

| field | type | default | notes |
|---|---|---|---|
| `audio_url` | string | – | https only. Redirects must stay https. Hosts that resolve to private addresses are refused. |
| `audio_base64` | string | – | The file itself, base64 or a `data:` URL. Small files only: see the limits below. |
| `model` | string | `parakeet-tdt-0.6b-v2` | or `parakeet-tdt-0.6b-v3`. The onnx-asr names (`nemo-parakeet-tdt-0.6b-v2`) also work. |
| `language` | string | `en` for v2, `null` for v3 | Only a label echoed in the output. Neither model takes a language hint. |
| `word_timestamps` | bool | `true` | Set it to `false` to get only `text` and `vad`. `timestamps` is accepted as an alias. |
| `source_id` | string | `"audio"` | Your own id for the audio (1-200 characters), echoed back so you can match the result to its file. |

Give exactly one of `audio_url` or `audio_base64`. The worker rejects unknown keys.

### Response

```json
{
  "source_id": "clip-42",
  "model": "nemo-parakeet-tdt-0.6b-v2",
  "model_revision": "d42ebff74ad2e495ee3b64dabafa5950b30307d0",
  "language": "en",
  "duration_s": 10.003,
  "text": "Four score and seven years ago. our fathers brought forth on this continent a new nation, ...",
  "vad": [[0.418, 2.206], [2.402, 5.406], ...],
  "words": [
    {"text": "Four", "start_s": 0.498, "end_s": 0.818},
    {"text": "score", "start_s": 0.818, "end_s": 1.138}
  ],
  "provider": "CUDAExecutionProvider",
  "timing_s": {"download": 0.21, "decode": 0.05, "transcribe": 0.18, "model_load": 0.0, "worker_startup": 0.0, "total": 0.45},
  "realtime_factor": 55.6,
  "cold_start": false
}
```

- `words` gives `start_s` and `end_s` in seconds from the start of the file. The punctuation and capitals the model
  writes stay attached to the word. A word ends where the next one starts. The last word of a speech segment ends at most 1 s
  after it starts.
- `vad` lists the voice-activity segments the transcription ran on, as `[start_s, end_s]`.
- `model` is the onnx-asr model name. `source_id`, `model`, `words` and `vad` form a transcript record you can store as it is.
- `timing_s` is in seconds. `realtime_factor` is audio seconds per second of transcription; higher is faster.
- `timing_s.model_load` is the time to load the model when this job was the one that loaded it.
  `worker_startup` is the worker's own start-up, reported on its first job (`cold_start: true`).
- There is no long-audio mode. Every request goes through the same path whatever its length, and the only state a
  request leaves behind is the model it loaded, so one long file never changes how later requests are handled.

### Errors

A failed job comes back from RunPod with `status: "FAILED"` and `error: "<CODE>: <message>"`:

| code | meaning |
|---|---|
| `INVALID_INPUT` | missing, conflicting or malformed fields |
| `UNSUPPORTED_MODEL` | an unknown model name |
| `URL_NOT_ALLOWED` | not https, or the host resolves to a non-public address |
| `DOWNLOAD_FAILED` | an HTTP error, an empty body or too many redirects |
| `DOWNLOAD_TIMEOUT` | the connect, read or total download time limit was exceeded |
| `FILE_TOO_LARGE` | over `MAX_DOWNLOAD_BYTES` (URL) or `MAX_BASE64_BYTES` (base64) |
| `AUDIO_TOO_LONG` | over `MAX_DURATION_S` |
| `NO_AUDIO_STREAM` | the file has no audio track |
| `DECODE_FAILED` | ffmpeg can't read the file |
| `TRANSCRIBE_FAILED` | the model failed, for example with CUDA out of memory |
| `INTERNAL` | anything else (the worker logs only the stack frames, never the message) |

Messages never include the URL, its query string or any audio. The worker logs the host, the byte count, the duration and
the timings. It sends no telemetry.

### Calling it

Use `/run` and poll `/status` for anything long. `/runsync` holds the connection only for a limited time and is meant for
short clips.

```sh
curl -s -X POST "https://api.runpod.ai/v2/$ENDPOINT_ID/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d '{"input": {"audio_url": "https://...presigned...", "model": "parakeet-tdt-0.6b-v2"}}'
# -> {"id": "JOB_ID", "status": "IN_QUEUE"}

curl -s "https://api.runpod.ai/v2/$ENDPOINT_ID/status/JOB_ID" -H "Authorization: Bearer $RUNPOD_API_KEY"
# -> {"status": "COMPLETED", "executionTime": 41234, "delayTime": 812, "output": {...}}
```

RunPod caps a request body at 10 MB for `/run` and 20 MB for `/runsync`. Send large files as a presigned URL. A presigned
URL should live longer than the job's queue time plus its download time.

## Deploy on RunPod

The image is public on GHCR, so RunPod needs no registry credentials.

```
ghcr.io/inventionsbyhamid/parakeet-runpod-worker:main          # latest build of main
ghcr.io/inventionsbyhamid/parakeet-runpod-worker:sha-<commit>  # immutable; pin this in production
ghcr.io/inventionsbyhamid/parakeet-runpod-worker:<version>     # from v* tags
```

Create the endpoint in **Serverless → New Endpoint → Import from Docker Registry**:

| setting | value |
|---|---|
| Container image | `ghcr.io/inventionsbyhamid/parakeet-runpod-worker:sha-<commit>` |
| GPU | 16 GB or 24 GB tier (A4000/A4500/RTX 4000, or L4/A5000/3090). An fp32 model's weights are 2.5 GB; an estimated 3-4 GB of VRAM per loaded model, not yet measured. |
| Allowed CUDA versions | 12.8 and newer. The image carries the CUDA 12.9 runtime and cuDNN 9.29 from pip; minor-version compatibility would run on older 12.x drivers, but 12.8+ avoids the edge cases. |
| Container disk | 20 GB (the image is about 9 GB, plus room for a downloaded file and its wav) |
| Max workers | 1-2 to start |
| Active (min) workers | 0 |
| Idle timeout | 5 s or less. Idle time is billed, and workers have been seen to stay "running" for another 60-90 s after a job anyway. |
| Execution timeout | 1800 s. An estimate: a 3 h file has not been timed on a GPU yet, so adjust after the first long job. |
| FlashBoot | on |
| Environment | none required; see the table below |

The worker loads the default model at start, so a misconfigured GPU fails the worker instead of the first job.
It refuses to run on CPU when `DEVICE=cuda` (the default), so a broken driver never bills GPU time for CPU work.

### Configuration (environment variables)

| variable | default | |
|---|---|---|
| `PRELOAD_MODELS` | `parakeet-tdt-0.6b-v2` | Comma list loaded at worker start; other models load on first use. Empty means lazy. |
| `DEVICE` | `cuda` | `cpu` for tests without a GPU |
| `MAX_DURATION_S` | `14400` | 4 h |
| `MAX_DOWNLOAD_BYTES` | `2147483648` | 2 GiB |
| `MAX_BASE64_BYTES` | `14000000` | decoded size |
| `DOWNLOAD_CONNECT_TIMEOUT_S` / `DOWNLOAD_READ_TIMEOUT_S` / `DOWNLOAD_TIMEOUT_S` | `10` / `60` / `600` | |
| `DECODE_TIMEOUT_S` | `900` | |
| `VAD_BATCH_SIZE` | `8` | Speech segments sent to the GPU per batch (onnx-asr's default) |
| `CUDNN_CONV_ALGO_SEARCH` | `HEURISTIC` | `EXHAUSTIVE` re-benchmarks every new input shape, and segment lengths vary |
| `ALLOW_PRIVATE_URLS` | `false` | Allows URLs on private networks (local testing only) |
| `LOG_LEVEL` | `INFO` | the worker's own logs |
| `RUNPOD_LOG_LEVEL` | `INFO` (set in the image) | The RunPod SDK logs whole job inputs at `DEBUG`, presigned URLs included, so keep it at `INFO` or above |

## Cost

RunPod bills a serverless worker per second while it runs, from its start through its idle timeout:

```
cost per job ≈ executionTime_s × price_per_s
             + (cold start s + idle timeout s) × price_per_s   ← paid once per worker start, shared by the jobs it serves
```

`executionTime` (in ms) is in every `/status` response, and the job's own `timing_s` splits it into download, decode and
transcribe. For example, at $0.00032/s, a job that runs for 40 s costs about $0.0128.

As an illustration, RunPod's endpoint-configuration docs listed $0.00016/s for 16 GB and $0.00019/s for 24 GB in December
2026, but its pricing page and console show other figures. Use the per-second price the console shows for your tier.
Parakeet 0.6B fits on the smallest tier. Measure `realtime_factor` on each tier you consider: a faster GPU is cheaper only if it is
faster by more than its price ratio.

## Local test

RunPod's SDK runs the handler once against `test_input.json`, or against inline JSON, when it runs outside RunPod:

```sh
docker run --rm --gpus all ghcr.io/inventionsbyhamid/parakeet-runpod-worker:main \
  python -u handler.py --test_input '{"input": {"audio_url": "https://raw.githubusercontent.com/runpod-workers/sample-inputs/cd21c32e5db4a3c2e323318266b15ecdbc5eb29a/audio/gettysburg.wav"}}'

# no GPU:
docker run --rm -e DEVICE=cpu ghcr.io/inventionsbyhamid/parakeet-runpod-worker:main python -u handler.py \
  --test_input "$(cat test_input.json)"
```

The end-to-end check that CI runs inside the built image on CPU, with no network:

```sh
curl -fsSL -o /tmp/gettysburg.wav https://raw.githubusercontent.com/runpod-workers/sample-inputs/cd21c32e5db4a3c2e323318266b15ecdbc5eb29a/audio/gettysburg.wav
docker run --rm --network none -e DEVICE=cpu -e PRELOAD_MODELS= -v "$PWD/tests:/tests:ro" -v /tmp:/sample:ro \
  ghcr.io/inventionsbyhamid/parakeet-runpod-worker:main python /tests/e2e.py /sample/gettysburg.wav
```

## How it's built

- **Pins.** The base image and ffmpeg are pinned by digest, Python 3.12.16, every Python package with its hash in `uv.lock`,
  and every model file by Hugging Face commit and sha256 in `models.json`. The build fails if a file changes upstream.
- **Model revisions.** These are the `onnx-asr-v0.13` tags of
  [istupakov/parakeet-tdt-0.6b-v2-onnx](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx) and
  [istupakov/parakeet-tdt-0.6b-v3-onnx](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx), in full precision
  (fp32), with Silero VAD v6.2. The December 2026 re-exports on those repos' `main` branches change the weights and need a
  newer onnx-asr; switching to them is a deliberate upgrade with its own accuracy check.
- **CUDA.** onnxruntime-gpu 1.26.0 is the last PyPI build for CUDA 12. Its CUDA and cuDNN libraries come from NVIDIA's pip
  wheels on a slim Python base, with no multi-GB CUDA base image. CI checks with `ldd` that the CUDA provider's libraries resolve.
- **Layers.** The model layers sit at the bottom and the code at the top, so a code change re-pulls only a few KB.
- **User.** The worker runs as non-root user 10001.
- **VAD on CPU.** Silero runs a tiny step every 32 ms of audio, which is cheaper on CPU than as thousands of GPU launches.
  Parakeet runs on the GPU.
- **ffmpeg** comes from [mwader/static-ffmpeg](https://github.com/wader/static-ffmpeg) (GPL builds; sources there).

## Credits

- [NVIDIA Parakeet TDT 0.6B v2 / v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (CC-BY-4.0): the models.
- [istupakov/onnx-asr](https://github.com/istupakov/onnx-asr) (MIT) and its ONNX exports: the inference engine and the VAD
  segmentation this worker relies on.
- [Silero VAD](https://github.com/snakers4/silero-vad) (MIT).
- [sruckh/parakeet-runpod](https://github.com/sruckh/parakeet-runpod): the idea of a Parakeet RunPod worker that takes
  presigned-URL or base64 input. No code was copied: that repo has no licence, and this worker is written from scratch on a
  different engine.
- [runpod-workers/sample-inputs](https://github.com/runpod-workers/sample-inputs) (MIT): the Gettysburg sample used in CI.

## License

MIT. The models keep their own licences (CC-BY-4.0 for Parakeet).
