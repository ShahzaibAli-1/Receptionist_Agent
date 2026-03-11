"""
config.py — Central configuration for the Urdu Medical Receptionist Agent.
All tunable parameters live here; secrets are loaded from .env.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── API Keys ─────────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY: str   = os.getenv("GROQ_API_KEY", "")

# ─── Audio Recording ──────────────────────────────────────────────────────────
SAMPLE_RATE: int        = 16_000   # Hz  — required by most ASR models
CHUNK_DURATION: float   = 0.1      # seconds per VAD chunk (100 ms)

# Energy-based Voice Activity Detection
# Raise ENERGY_THRESHOLD if the mic picks up too much background noise.
# Lower it if the agent misses soft speech.
ENERGY_THRESHOLD: float = 0.008    # RMS amplitude (0.0 – 1.0)

# How long silence must last before recording stops (seconds)
SILENCE_DURATION: float = 1.8

# Hard cap on a single recording (seconds)
MAX_RECORDING_DURATION: int = 30

# ─── STT — Groq Whisper ───────────────────────────────────────────────────────
# whisper-large-v3        →  best accuracy for Urdu (recommended)
# whisper-large-v3-turbo  →  ~2× faster but noticeably weaker on Urdu
GROQ_WHISPER_MODEL: str = "whisper-large-v3"

# ─── LLM Brain — Groq LLaMA ──────────────────────────────────────────────────
# Reuses the GROQ_API_KEY already used for Whisper STT
# llama-3.3-70b-versatile  →  best Urdu quality, ~200-500 ms on Groq LPUs
# llama-3.1-8b-instant     →  faster but weaker multilingual ability
GROQ_LLM_MODEL: str = "llama-3.3-70b-versatile"

# ─── TTS — Microsoft Edge TTS (free, no API key) ──────────────────────────────
# edge-tts is open-source (MIT).  Voices available for Urdu:
#   ur-PK-UzmaNeural  →  Female Pakistani Urdu (default)
#   ur-PK-AsadNeural  →  Male  Pakistani Urdu
# Change the voice in tts_module.py (_VOICE constant) if desired.
