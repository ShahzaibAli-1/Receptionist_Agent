"""
agent.py — Orchestrates the full STT → LLM → TTS pipeline.

Data flow per turn
------------------
  Microphone
      │
      ▼
  AudioRecorder.record()          ← energy-based VAD
      │ float32 numpy array
      ▼
  STTEngine.transcribe()          ← Groq Whisper large-v3  (~300-500 ms)
      │ Urdu text string
      ▼
  LLMBrain.get_response()         ← Groq LLaMA 3.3-70B     (~200-500 ms)
      │ Urdu reply string
      ▼
  TTSEngine.speak()               ← ElevenLabs flash v2.5  (~150-300 ms)
      │
      ▼
  Speaker
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from typing import Callable

from audio_recorder import AudioRecorder
from llm_module import LLMBrain
from stt_module import STTEngine
from tts_module import TTSEngine


_BANNER = """
╔══════════════════════════════════════════════════════════╗
║   🏥  اردو طبی رسیپشنسٹ ایجنٹ                          ║
║       Urdu Medical Receptionist Agent                    ║
╠══════════════════════════════════════════════════════════╣
║  STT : Groq Whisper (whisper-large-v3)                  ║
║  LLM : Groq LLaMA 3.3-70B (llama-3.3-70b-versatile)    ║
║  TTS : Edge TTS    (ur-PK-UzmaNeural, free neural)       ║
╚══════════════════════════════════════════════════════════╝
"""


class ReceptionistAgent:
    """End-to-end Urdu-speaking medical receptionist voice agent."""

    def __init__(
        self,
        calibrate_mic: bool = False,
        callbacks: dict[str, Callable] | None = None,
    ) -> None:
        self._cb = callbacks or {}
        silent = bool(callbacks)          # suppress terminal output when UI drives

        if not silent:
            print(_BANNER)
            print("⏳  Initialising modules…\n")

        self.recorder = AudioRecorder()
        if calibrate_mic:
            self.recorder.calibrate()
        if not silent:
            print("✅  Audio Recorder  (energy VAD)")

        self.stt = STTEngine()
        if not silent:
            print("✅  STT Engine      (Groq Whisper large-v3)")

        self.tts = TTSEngine()
        if not silent:
            print("✅  TTS Engine      (Edge TTS — ur-PK-UzmaNeural)")

        self.llm = LLMBrain()
        if not silent:
            print("✅  LLM Brain       (Groq LLaMA 3.3-70B)\n")

        self._records_dir = "patient_records"
        os.makedirs(self._records_dir, exist_ok=True)

    # ── private helpers ──────────────────────────────────────────────────────

    def _notify(self, event: str, payload=None) -> None:
        """Fire a UI callback safely from the agent thread."""
        fn = self._cb.get(event)
        if fn:
            try:
                fn(payload) if payload is not None else fn()
            except Exception:
                pass

    @staticmethod
    def _divider() -> None:
        print("\n" + "─" * 60)

    @staticmethod
    def _fmt_ms(seconds: float) -> str:
        return f"{seconds * 1000:.0f} ms"

    def _save_record(self, data: dict) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self._records_dir, f"patient_{ts}.json")
        data["recorded_at"] = datetime.now().isoformat()
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        return path

    # ── main loop ────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Start the receptionist; runs until conversation completes or Ctrl-C."""
        silent = bool(self._cb)
        if not silent:
            print("=" * 60)
            print("  Ready — press Ctrl-C at any time to quit.")
            print("=" * 60 + "\n")

        try:
            # ── Opening greeting ──────────────────────────────────────────────
            self._notify("status", "greeting")
            if not silent:
                print("🤖  ثمرہ: ", end="", flush=True)
            greeting = self.llm.start_conversation()
            if not silent:
                print(greeting)
            self._notify("agent_msg", greeting)
            self._notify("status", "speaking")
            self.tts.speak(greeting)
            self._notify("status", "idle")

            # ── Conversation loop ─────────────────────────────────────────────
            while True:
                if not silent:
                    self._divider()

                # 1. Record patient speech
                self._notify("status", "listening")
                audio = self.recorder.record()
                if audio is None:
                    notice = "آپ کی آواز نہیں سنائی دی، براہ کرم دوبارہ بولیں۔"
                    if not silent:
                        print(f"⚠️  {notice}")
                    self._notify("agent_msg", notice)
                    self._notify("status", "speaking")
                    self.tts.speak(notice)
                    self._notify("status", "idle")
                    continue

                # 2. STT — speech → text
                self._notify("status", "processing")
                t0 = time.perf_counter()
                patient_text = self.stt.transcribe(audio)
                stt_ms = time.perf_counter() - t0

                if not patient_text:
                    notice = "معاف کیجیے، سمجھ نہیں آیا۔ براہ کرم دوبارہ کہیں۔"
                    if not silent:
                        print(f"⚠️  {notice}")
                    self._notify("agent_msg", notice)
                    self._notify("status", "speaking")
                    self.tts.speak(notice)
                    self._notify("status", "idle")
                    continue

                if not silent:
                    print(f"👤  مریض  :  {patient_text}")
                    print(f"    ⏱  STT  :  {self._fmt_ms(stt_ms)}")
                self._notify("patient_msg", patient_text)

                # 3. LLM — generate Urdu reply
                t1 = time.perf_counter()
                agent_reply = self.llm.get_response(patient_text)
                llm_ms = time.perf_counter() - t1

                if not silent:
                    print(f"\n🤖  ثمرہ  :  {agent_reply}")
                    print(f"    ⏱  LLM  :  {self._fmt_ms(llm_ms)}")
                self._notify("agent_msg", agent_reply)

                # 4. TTS — speak reply
                self._notify("status", "speaking")
                t2 = time.perf_counter()
                self.tts.speak(agent_reply)
                tts_ms = time.perf_counter() - t2
                self._notify("status", "idle")

                if not silent:
                    print(f"    ⏱  TTS  :  {self._fmt_ms(tts_ms)}")
                    print(f"    ⏱  Round-trip: {self._fmt_ms(stt_ms+llm_ms+tts_ms)}")

                # 5. Check if the agent has finished collecting data
                if self.llm.is_complete():
                    self._notify("status", "processing")
                    self._on_complete()
                    break

        except KeyboardInterrupt:
            if not silent:
                print("\n\n⚠️  Interrupted by user.")

        if not silent:
            print("\n" + "=" * 60)
            print("  Session ended. Goodbye! / خداحافظ!")
            print("=" * 60)

    def _on_complete(self) -> None:
        """Extract structured data and persist it after the conversation ends."""
        print("\n✅  Conversation complete.  Extracting patient record…")
        data = self.llm.extract_patient_data()
        self._notify("patient_data", data)
        self._notify("status", "complete")

        if data:
            path = self._save_record(data)
            print(f"\n📋  Patient record saved → {path}")
            for key, value in data.items():
                if key != "recorded_at":
                    print(f"    • {key}:  {value}")
        else:
            print("⚠️  Could not extract structured data from the conversation.")
