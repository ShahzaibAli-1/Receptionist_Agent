"""
llm_module.py — Conversation brain using Groq LLaMA 3.3-70B.

Why Groq + LLaMA?
- Runs on Groq LPUs → ~200-500 ms latency (same hardware as Whisper STT)
- llama-3.3-70b-versatile: strong multilingual / Urdu understanding
- Reuses the existing GROQ_API_KEY — no second API service needed
- Very generous free tier (no 429 quota issues)

Conversation design
-------------------
The system prompt instructs the model to:
  1. Act as "ثمرہ" (Samara), a warm Urdu-speaking clinic receptionist.
  2. Collect exactly 6 pieces of patient info, one question at a time.
  3. Emit the sentinel token CONVERSATION_COMPLETE after the patient
     confirms the final summary — the agent loop watches for this.
  4. Always respond in Urdu (Nastaliq/Naskh script).
"""

from __future__ import annotations

import json
import re

from groq import Groq

from config import GROQ_API_KEY, GROQ_LLM_MODEL

# ── System prompt (shown once; Gemini follows it across the whole session) ─────

_SYSTEM_PROMPT = """\
آپ ایک پیشہ ورانہ اور دوستانہ طبی کلینک کی رسیپشنسٹ ہیں۔ آپ کا نام "ثمرہ" ہے۔

آپ **صرف اردو زبان** میں بات کریں گی — نہ انگریزی، نہ کوئی اور زبان۔

آپ کو مریض سے درج ذیل معلومات یکے بعد دیگرے اکٹھی کرنی ہیں:

۱. پورا نام
۲. عمر
۳. رابطہ نمبر (موبائل نمبر)
۴. کیا یہ پہلی بار آئے ہیں یا پہلے بھی آ چکے ہیں؟
۵. پچھلی بیماریاں یا طبی تاریخ (مثلاً: ذیابیطس، بلڈ پریشر، دل کی بیماری وغیرہ — اگر کوئی نہ ہو تو "کوئی نہیں" کہیں)
۶. آج کی تکلیف یا شکایت

اہم ہدایات:
- ایک وقت میں صرف ایک سوال پوچھیں
- مختصر اور سادہ جملے استعمال کریں (زیادہ سے زیادہ ۲-۳ جملے)
- مریض کے جواب کو غور سے سنیں اور متعلقہ اگلا سوال پوچھیں
- اگر جواب واضح نہ ہو تو شائستگی سے وضاحت مانگیں
- جب تمام ۶ معلومات اکٹھی ہو جائیں تو اردو میں مکمل خلاصہ پیش کریں اور تصدیق مانگیں
- تصدیق ملنے پر شکریہ کہیں اور اپنے جواب کے آخر میں صرف یہ الفاظ لکھیں: CONVERSATION_COMPLETE
- CONVERSATION_COMPLETE صرف اسی وقت لکھیں جب تمام معلومات جمع ہو جائیں اور مریض نے تصدیق کر دی ہو
"""

_EXTRACTION_PROMPT = """\
نیچے دی گئی گفتگو سے مریض کی معلومات نکال کر **صرف** اس JSON فارمیٹ میں دیں — کوئی اضافی متن نہیں:

{
  "نام": "",
  "عمر": "",
  "فون_نمبر": "",
  "پہلی_بار": "",
  "پچھلی_بیماریاں": "",
  "آج_کی_شکایت": ""
}
"""

class LLMBrain:
    """
    Drives the patient intake conversation using Groq LLaMA.
    Maintains message history locally and sends it with every request
    (stateless API, stateful client).
    """

    def __init__(self) -> None:
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is missing. "
                "Copy .env.example → .env and fill in your key."
            )
        self._client = Groq(api_key=GROQ_API_KEY)
        self.conversation_complete: bool = False
        # Full message history sent to the model each turn
        self._messages: list[dict] = [
            {"role": "system", "content": _SYSTEM_PROMPT}
        ]

    # ── private helpers ──────────────────────────────────────────────────────

    def _call(self, extra_messages: list[dict] | None = None) -> str:
        """Send current history (+ optional extras) and return the reply text."""
        messages = self._messages + (extra_messages or [])
        response = self._client.chat.completions.create(
            model=GROQ_LLM_MODEL,
            messages=messages,
            temperature=0.65,
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()

    @staticmethod
    def _clean(text: str) -> str:
        return text.strip()

    # ── public API ───────────────────────────────────────────────────────────

    def start_conversation(self) -> str:
        """
        Generate the receptionist's opening greeting + first question.
        """
        trigger = "مریض ابھی کلینک میں داخل ہوا ہے۔ خوش آمدید کہیں اور پہلا سوال پوچھیں۔"
        reply = self._call([{"role": "user", "content": trigger}])
        # Seed history with the trigger and assistant reply
        self._messages.append({"role": "user", "content": trigger})
        self._messages.append({"role": "assistant", "content": reply})
        return reply

    def get_response(self, patient_text: str) -> str:
        """
        Send the patient's transcribed utterance and get the agent reply.
        Sets `conversation_complete` flag when the sentinel is detected.
        """
        self._messages.append({"role": "user", "content": patient_text})
        reply = self._call()

        if "CONVERSATION_COMPLETE" in reply:
            self.conversation_complete = True
            reply = reply.replace("CONVERSATION_COMPLETE", "").strip()

        self._messages.append({"role": "assistant", "content": reply})
        return reply

    def is_complete(self) -> bool:
        """True once the model has declared the conversation finished."""
        return self.conversation_complete

    def extract_patient_data(self) -> dict:
        """
        Ask the LLM to parse the conversation history into structured JSON.
        Returns an empty dict on failure.
        """
        if len(self._messages) <= 1:   # only system prompt, no real conversation
            return {}

        extraction_messages = [
            {"role": "system", "content": "You extract structured data from conversation transcripts and return only valid JSON."},
            {"role": "user",   "content": (
                "گفتگو:\n"
                + "\n".join(
                    f"{m['role']}: {m['content']}"
                    for m in self._messages
                    if m["role"] != "system"
                )
                + "\n\n" + _EXTRACTION_PROMPT
            )},
        ]

        try:
            response = self._client.chat.completions.create(
                model=GROQ_LLM_MODEL,
                messages=extraction_messages,
                temperature=0.0,
                max_tokens=400,
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            return json.loads(raw)
        except Exception as exc:
            print(f"⚠️  Data extraction error: {exc}")
            return {}
