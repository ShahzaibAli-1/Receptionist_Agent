# 🏥 Urdu Medical Receptionist Agent — اردو طبی رسیپشنسٹ ایجنٹ

A low-latency, voice-driven medical receptionist that **speaks and understands Urdu**.  
The agent greets patients, collects their intake information through natural conversation, and saves a structured patient record as JSON.

---

## Architecture

```
Microphone
    │
    ▼  (energy-based VAD)
AudioRecorder                 audio_recorder.py
    │  float32 numpy array
    ▼  (~200-400 ms)
Groq Whisper STT              stt_module.py
    │  Urdu text
    ▼  (~500-900 ms)
Google Gemini 1.5 Flash       llm_module.py
    │  Urdu reply
    ▼  (~200-400 ms)
Microsoft Edge TTS            tts_module.py
    │  MP3 audio
    ▼
Speaker
```

### Why this stack?

| Component | Choice | Reason |
|-----------|--------|--------|
| **STT** | Groq Whisper `whisper-large-v3-turbo` | Runs on Groq LPUs → ~200-400 ms latency; native Urdu (`language="ur"`) |
| **LLM** | Google Gemini 1.5 Flash | Best-in-class Urdu quality; fast; generous free tier |
| **TTS** | Microsoft Edge TTS `ur-PK-UzmaNeural` | Free; high-quality Pakistani Urdu female voice; ~200-400 ms |

**Total added latency per turn (excluding speech duration): ~0.9 – 1.7 seconds**

---

## Information Collected

The agent (named **ثمرہ / Samara**) collects the following — one question at a time — entirely in Urdu:

1. مریض کا پورا نام — Full name
2. عمر — Age
3. رابطہ نمبر — Contact / mobile number
4. پہلی بار / دوبارہ — First visit or returning patient?
5. پچھلی بیماریاں — Previous medical conditions / history
6. آج کی شکایت — Today's complaint / symptoms

After collecting all six, the agent presents an Urdu summary, asks for confirmation, then saves a JSON record in `patient_records/`.

---

## Setup

### 1 · Prerequisites

- Python 3.10 or newer
- A working microphone and speakers
- Two free API keys (see below)

### 2 · Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows note:** If `sounddevice` fails to find an audio device, install the  
> [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) and restart.

### 3 · API keys

| Key | Where to get it |
|-----|----------------|
| `GEMINI_API_KEY` | <https://aistudio.google.com/app/apikey> (free) |
| `GROQ_API_KEY`   | <https://console.groq.com/keys> (free, generous limits) |

```bash
# Copy the template
copy .env.example .env   # Windows
cp .env.example .env     # macOS / Linux

# Then open .env and fill in your keys
```

### 4 · Run

```bash
# Normal start
python main.py

# Auto-calibrate microphone for background noise first
python main.py --calibrate
```

---

## Project Structure

```
Receptionist Agent/
├── main.py             # Entry point
├── agent.py            # Pipeline orchestrator (STT→LLM→TTS loop)
├── audio_recorder.py   # Microphone capture + energy-based VAD
├── stt_module.py       # Groq Whisper integration
├── llm_module.py       # Google Gemini conversation brain
├── tts_module.py       # Microsoft Edge TTS playback
├── config.py           # All tunable parameters
├── requirements.txt    # Python dependencies
├── .env.example        # API key template
└── patient_records/    # Auto-created; JSON patient records saved here
```

---

## Configuration (`config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ENERGY_THRESHOLD` | `0.008` | Mic sensitivity. Raise if background noise triggers false starts. |
| `SILENCE_DURATION` | `1.8` s | Pause duration that stops recording. |
| `TTS_VOICE` | `ur-PK-UzmaNeural` | Urdu female voice. Change to `ur-PK-AsadNeural` for male. |
| `TTS_RATE` | `+0%` | Speech rate. `+15%` for faster, `-10%` for slower. |
| `GROQ_WHISPER_MODEL` | `whisper-large-v3-turbo` | Faster but slightly less accurate than `whisper-large-v3`. |
| `GEMINI_MODEL` | `gemini-1.5-flash` | LLM model. Change to `gemini-2.0-flash` if available. |

---

## Latency Breakdown (typical)

```
STT  (Groq Whisper)         200 – 400 ms
LLM  (Gemini 1.5 Flash)     500 – 900 ms
TTS  (Edge TTS synthesis)   200 – 400 ms
─────────────────────────────────────────
Total added delay            ~0.9 – 1.7 s
```

Each turn prints measured latencies to the console so you can monitor performance.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Agent doesn't hear speech | Lower `ENERGY_THRESHOLD` in `config.py` or run `--calibrate` |
| Too much background noise triggers recording | Raise `ENERGY_THRESHOLD` |
| Pygame / audio errors on Windows | Run as administrator; ensure no other app blocks the audio device |
| `GROQ_API_KEY` / `GEMINI_API_KEY` errors | Confirm `.env` is filled correctly and `python-dotenv` is installed |
| Transcription in wrong language | Whisper is forced to Urdu (`language="ur"`); ensure you speak Urdu |
