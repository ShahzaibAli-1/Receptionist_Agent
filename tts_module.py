"""
tts_module.py — Text-to-Speech via Microsoft Edge TTS.

Why Edge TTS?
- Completely free — no API key, no subscription, no rate limits
- edge-tts Python package is open-source (MIT licence)
- ur-PK-UzmaNeural: high-quality neural Pakistani Urdu female voice
  (also available: ur-PK-AsadNeural for a male voice)
- Requires internet, same as Groq STT / LLM already in this project
- ~150-400 ms synthesis latency over a normal broadband connection
"""

from __future__ import annotations

import asyncio
import os
import tempfile

import edge_tts
import pygame

# ── Voice ──────────────────────────────────────────────────────────────────────
_VOICE = "ur-PK-UzmaNeural"   # Female Pakistani Urdu
# Swap to "ur-PK-AsadNeural" for a male voice


async def _synthesize_to_file(text: str, path: str) -> None:
    """Stream Edge TTS audio to *path* (MP3)."""
    communicate = edge_tts.Communicate(text, _VOICE)
    await communicate.save(path)


class TTSEngine:
    """Synthesises Urdu text via Edge TTS and plays through the default speaker."""

    def __init__(self) -> None:
        pygame.mixer.pre_init(frequency=24_000, size=-16, channels=1, buffer=512)
        pygame.mixer.init()

    # ── public API ───────────────────────────────────────────────────────────

    def speak(self, text: str) -> None:
        """
        Synthesise *text* to a temporary MP3 then play it (blocking until done).
        Silently returns if *text* is empty.
        """
        text = (text or "").strip()
        if not text:
            return

        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp3")
        os.close(tmp_fd)

        try:
            asyncio.run(_synthesize_to_file(text, tmp_path))
            pygame.mixer.music.load(tmp_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.wait(30)

        except Exception as exc:
            print(f"⚠️  TTS error: {exc}")
        finally:
            pygame.mixer.music.unload()
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def __del__(self) -> None:
        try:
            pygame.mixer.quit()
        except Exception:
            pass
