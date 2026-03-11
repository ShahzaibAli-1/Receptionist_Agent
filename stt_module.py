"""
stt_module.py — Speech-to-Text via Groq's hosted Whisper.

Why Groq Whisper?
- Runs whisper-large-v3-turbo on custom LPU hardware → ~200-400 ms latency
- Native Urdu transcription (language="ur")
- Simple REST API, generous free tier
"""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf
from groq import Groq

from config import GROQ_API_KEY, GROQ_WHISPER_MODEL, SAMPLE_RATE


class STTEngine:
    """Transcribes Urdu audio using Groq Whisper."""

    def __init__(self) -> None:
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is missing. "
                "Copy .env.example → .env and fill in your key."
            )
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model  = GROQ_WHISPER_MODEL

    # ── private helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _to_wav_bytes(audio: np.ndarray, sample_rate: int) -> io.BytesIO:
        """Encode a float32 numpy array as 16-bit PCM WAV in memory."""
        buf = io.BytesIO()
        sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
        buf.seek(0)
        return buf

    # ── public API ───────────────────────────────────────────────────────────

    def transcribe(self, audio: np.ndarray) -> str:
        """
        Convert a float32 audio array to Urdu text.

        Parameters
        ----------
        audio : np.ndarray
            Float32 audio normalised to [-1, 1] at SAMPLE_RATE Hz.

        Returns
        -------
        str
            Transcribed Urdu text, or empty string on failure.
        """
        wav_buf = self._to_wav_bytes(audio, SAMPLE_RATE)

        try:
            result = self.client.audio.transcriptions.create(
                file=("audio.wav", wav_buf, "audio/wav"),
                model=self.model,
                language="ur",          # Force Urdu; avoids mis-detection
                response_format="verbose_json",  # Includes word-level confidence
                temperature=0.0,        # Deterministic transcription
            )
            if isinstance(result, str):
                return result.strip()
            # verbose_json returns an object with .text
            text = getattr(result, "text", "") or ""
            return text.strip()

        except Exception as exc:
            print(f"⚠️  STT error: {exc}")
            return ""
