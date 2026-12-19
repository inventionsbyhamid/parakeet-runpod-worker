"""Errors a request can end with. The handler returns them as {"error": "<CODE>: <message>"}.

Messages never carry a URL, its query string or audio content.
"""

from __future__ import annotations

INVALID_INPUT = "INVALID_INPUT"
UNSUPPORTED_MODEL = "UNSUPPORTED_MODEL"
URL_NOT_ALLOWED = "URL_NOT_ALLOWED"
DOWNLOAD_FAILED = "DOWNLOAD_FAILED"
DOWNLOAD_TIMEOUT = "DOWNLOAD_TIMEOUT"
FILE_TOO_LARGE = "FILE_TOO_LARGE"
AUDIO_TOO_LONG = "AUDIO_TOO_LONG"
NO_AUDIO_STREAM = "NO_AUDIO_STREAM"
DECODE_FAILED = "DECODE_FAILED"
TRANSCRIBE_FAILED = "TRANSCRIBE_FAILED"
INTERNAL = "INTERNAL"


class WorkerError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
