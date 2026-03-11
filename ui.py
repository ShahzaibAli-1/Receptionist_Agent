"""
ui.py — Modern CustomTkinter GUI for the Urdu Medical Receptionist Agent.

Layout
──────
  ┌─────────────────────────────────────────────────────────────────┐
  │  🏥  [Header: clinic name + agent avatar + status badge]        │
  ├──────────────────────────────┬──────────────────────────────────┤
  │                              │  📋 مریض کی معلومات              │
  │     💬 Conversation          │  Patient Information              │
  │     (chat bubbles,           │  ─────────────────────────────── │
  │      auto-scroll)            │  ✓ / ○  6 field rows             │
  │                              │  Progress bar                    │
  ├──────────────────────────────┴──────────────────────────────────┤
  │  ● Status dot  |  State label  |  Latency strip  |  Tech stack  │
  └─────────────────────────────────────────────────────────────────┘

Threading
─────────
  - Main thread:   Tkinter event loop (all widget updates)
  - Worker thread: ReceptionistAgent.run()  (blocking I/O)
  - Communication: thread-safe queue.Queue polled every 50 ms
"""

from __future__ import annotations

import queue
import threading
from datetime import datetime
from typing import Any

import customtkinter as ctk

# ── Theme ─────────────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ── Palette ───────────────────────────────────────────────────────────────────
C = {
    "bg":           "#0F1117",   # main window background
    "header":       "#0B1730",   # top bar
    "sidebar":      "#111827",   # right info panel
    "chat":         "#161B27",   # chat area
    "agent_bubble": "#1A3A6B",   # agent message background
    "patient_bubble":"#1E2D4A",  # patient message background
    "field_row":    "#1A2035",   # sidebar field card
    "divider":      "#252D45",   # separator lines
    "accent":       "#38BDF8",   # sky-blue accent
    "accent2":      "#818CF8",   # indigo secondary
    "text":         "#F0F4FF",   # primary text
    "text2":        "#8899B4",   # secondary/muted text
    "listening":    "#34D399",   # green
    "processing":   "#FBBF24",   # amber
    "speaking":     "#60A5FA",   # blue
    "idle":         "#4B5563",   # gray
    "complete":     "#34D399",   # green
    "error":        "#F87171",   # red
}

# Status state → (label, colour, dot symbol)
STATUS_MAP: dict[str, tuple[str, str, str]] = {
    "greeting":   ("Starting conversation…",   C["speaking"],   "◉"),
    "listening":  ("🎤  Listening…  / سنا جا رہا ہے", C["listening"], "◉"),
    "processing": ("⚙️  Processing…  / پروسیسنگ",     C["processing"], "◌"),
    "speaking":   ("🔊  Speaking…  / بول رہی ہیں",    C["speaking"],  "◉"),
    "idle":       ("⏸  Ready",                         C["idle"],      "○"),
    "complete":   ("✅  Session Complete!  / مکمل",    C["complete"],  "◉"),
    "error":      ("❌  Error occurred",               C["error"],     "◉"),
}

# Sidebar field definitions: (json_key, display_urdu, display_en, icon)
FIELDS = [
    ("نام",             "نام",           "Full Name",        "👤"),
    ("عمر",             "عمر",           "Age",              "🎂"),
    ("فون_نمبر",        "فون نمبر",      "Phone",            "📱"),
    ("پہلی_بار",        "پہلی بار",      "First Visit",      "🏥"),
    ("پچھلی_بیماریاں",  "پچھلی بیماریاں","Medical History",  "📜"),
    ("آج_کی_شکایت",     "آج کی شکایت",  "Today's Complaint","🩺"),
]


class ReceptionistUI(ctk.CTk):
    """Main application window."""

    def __init__(self) -> None:
        super().__init__()

        self.title("🏥  طبی کلینک رسیپشنسٹ ایجنٹ  |  Medical Clinic Receptionist")
        self.geometry("1150x720")
        self.minsize(950, 600)
        self.configure(fg_color=C["bg"])

        self._q: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._stop = threading.Event()
        self._field_widgets: dict[str, tuple] = {}   # json_key → (dot_lbl, val_lbl)
        self._fields_filled: int = 0
        self._turn_count: int = 0

        self._build_header()
        self._build_body()
        self._build_status_bar()
        self._ani_frame = 0

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        # Give Tk time to render, then start agent
        self.after(300, self._start_agent)
        self.after(50,  self._poll_queue)
        self.after(600, self._animate_dot)

    # ═══════════════════════════════════════════════════════════════
    # Layout builders
    # ═══════════════════════════════════════════════════════════════

    def _build_header(self) -> None:
        hdr = ctk.CTkFrame(self, fg_color=C["header"], corner_radius=0, height=80)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        # Left: clinic icon + name
        left = ctk.CTkFrame(hdr, fg_color="transparent")
        left.pack(side="left", padx=20, pady=10)

        ctk.CTkLabel(
            left, text="🏥", font=("Segoe UI Emoji", 38)
        ).pack(side="left", padx=(0, 10))

        titles = ctk.CTkFrame(left, fg_color="transparent")
        titles.pack(side="left")
        ctk.CTkLabel(
            titles, text="طبی کلینک رسیپشنسٹ ایجنٹ",
            font=("Segoe UI", 19, "bold"), text_color=C["accent"]
        ).pack(anchor="w")
        ctk.CTkLabel(
            titles, text="Urdu Medical Receptionist Agent",
            font=("Segoe UI", 10), text_color=C["text2"]
        ).pack(anchor="w")

        # Right: agent avatar + name + badge
        right = ctk.CTkFrame(hdr, fg_color="transparent")
        right.pack(side="right", padx=22, pady=10)

        avatar = ctk.CTkFrame(
            right, fg_color="#1A3A6B", width=54, height=54, corner_radius=27
        )
        avatar.pack(side="left", padx=(0, 10))
        avatar.pack_propagate(False)
        ctk.CTkLabel(
            avatar, text="ث", font=("Segoe UI", 24, "bold"), text_color=C["accent"]
        ).pack(expand=True)

        info = ctk.CTkFrame(right, fg_color="transparent")
        info.pack(side="left")
        ctk.CTkLabel(
            info, text="ثمرہ", font=("Segoe UI", 14, "bold"), text_color=C["text"]
        ).pack(anchor="w")
        self._badge = ctk.CTkLabel(
            info, text="● Initializing",
            font=("Segoe UI", 10), text_color=C["idle"]
        )
        self._badge.pack(anchor="w")

    def _build_body(self) -> None:
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True)

        # ── Left: chat pane ───────────────────────────────────────
        chat_pane = ctk.CTkFrame(body, fg_color=C["chat"], corner_radius=0)
        chat_pane.pack(side="left", fill="both", expand=True)

        chat_header = ctk.CTkFrame(chat_pane, fg_color="transparent", height=36)
        chat_header.pack(fill="x", padx=16, pady=(10, 0))
        chat_header.pack_propagate(False)
        ctk.CTkLabel(
            chat_header, text="💬  Conversation / گفتگو",
            font=("Segoe UI", 12, "bold"), text_color=C["text2"]
        ).pack(side="left", anchor="w")
        self._turn_label = ctk.CTkLabel(
            chat_header, text="Turn 0",
            font=("Segoe UI", 10), text_color=C["text2"]
        )
        self._turn_label.pack(side="right", anchor="e")

        self._chat_frame = ctk.CTkScrollableFrame(
            chat_pane, fg_color="transparent",
            scrollbar_button_color=C["divider"],
            scrollbar_button_hover_color=C["accent2"],
        )
        self._chat_frame.pack(fill="both", expand=True, padx=10, pady=(4, 10))

        # ── Right: sidebar ────────────────────────────────────────
        sidebar = ctk.CTkFrame(body, fg_color=C["sidebar"], width=290, corner_radius=0)
        sidebar.pack(side="right", fill="y")
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

    def _build_sidebar(self, parent: ctk.CTkFrame) -> None:
        # Header
        ctk.CTkLabel(
            parent, text="📋  Patient Information",
            font=("Segoe UI", 13, "bold"), text_color=C["accent"]
        ).pack(pady=(16, 2), padx=16, anchor="w")
        ctk.CTkLabel(
            parent, text="مریض کی معلومات",
            font=("Segoe UI", 11), text_color=C["text2"]
        ).pack(padx=16, anchor="w")

        ctk.CTkFrame(parent, fg_color=C["divider"], height=1).pack(
            fill="x", padx=14, pady=(10, 8)
        )

        # Field rows
        for json_key, urdu_lbl, eng_lbl, icon in FIELDS:
            card = ctk.CTkFrame(parent, fg_color=C["field_row"], corner_radius=8)
            card.pack(fill="x", padx=12, pady=3)

            dot = ctk.CTkLabel(
                card, text="○", font=("Segoe UI", 15),
                text_color=C["idle"], width=26
            )
            dot.pack(side="left", padx=(10, 2), pady=8)

            inner = ctk.CTkFrame(card, fg_color="transparent")
            inner.pack(side="left", fill="x", expand=True, padx=4, pady=6)

            top_row = ctk.CTkFrame(inner, fg_color="transparent")
            top_row.pack(fill="x")
            ctk.CTkLabel(
                top_row, text=f"{icon}  {urdu_lbl}",
                font=("Segoe UI", 11, "bold"), text_color=C["text"]
            ).pack(side="left")
            ctk.CTkLabel(
                top_row, text=f"  {eng_lbl}",
                font=("Segoe UI", 9), text_color=C["text2"]
            ).pack(side="left")

            val = ctk.CTkLabel(
                inner, text="—", font=("Segoe UI", 10),
                text_color=C["text2"], wraplength=210, justify="left"
            )
            val.pack(anchor="w")

            self._field_widgets[json_key] = (dot, val)

        # Progress
        ctk.CTkFrame(parent, fg_color=C["divider"], height=1).pack(
            fill="x", padx=14, pady=(12, 6)
        )
        ctk.CTkLabel(
            parent, text="Progress", font=("Segoe UI", 10), text_color=C["text2"]
        ).pack(padx=16, anchor="w")

        self._progress_bar = ctk.CTkProgressBar(
            parent, fg_color=C["divider"], progress_color=C["accent"],
            height=8, corner_radius=4
        )
        self._progress_bar.pack(fill="x", padx=16, pady=(4, 2))
        self._progress_bar.set(0)

        self._progress_lbl = ctk.CTkLabel(
            parent, text="0 / 6 fields collected",
            font=("Segoe UI", 9), text_color=C["text2"]
        )
        self._progress_lbl.pack(padx=16, anchor="w")

        # Tech stack footer
        ctk.CTkFrame(parent, fg_color=C["divider"], height=1).pack(
            fill="x", padx=14, pady=(14, 6)
        )
        for line in ("STT: Groq Whisper large-v3",
                     "LLM: LLaMA 3.3-70B",
                     "TTS: Edge TTS ur-PK-UzmaNeural"):
            ctk.CTkLabel(
                parent, text=line, font=("Segoe UI", 8), text_color="#2F3E5A"
            ).pack(padx=16, anchor="w")

    def _build_status_bar(self) -> None:
        bar = ctk.CTkFrame(self, fg_color="#080C14", height=38, corner_radius=0)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)

        left = ctk.CTkFrame(bar, fg_color="transparent")
        left.pack(side="left", padx=16, pady=8)

        self._status_dot = ctk.CTkLabel(
            left, text="○", font=("Segoe UI", 16), text_color=C["idle"]
        )
        self._status_dot.pack(side="left", padx=(0, 6))

        self._status_lbl = ctk.CTkLabel(
            left, text="Initializing…",
            font=("Segoe UI", 11), text_color=C["text2"]
        )
        self._status_lbl.pack(side="left")

        right = ctk.CTkFrame(bar, fg_color="transparent")
        right.pack(side="right", padx=16)
        ctk.CTkLabel(
            right,
            text="Groq Whisper v3  •  LLaMA 3.3-70B  •  Edge TTS (ur-PK-UzmaNeural)",
            font=("Segoe UI", 8), text_color="#1E293B"
        ).pack()

    # ═══════════════════════════════════════════════════════════════
    # Chat bubble rendering
    # ═══════════════════════════════════════════════════════════════

    def _add_bubble(self, text: str, role: str) -> None:
        is_agent = (role == "agent")
        if role == "patient":
            self._turn_count += 1
            self._turn_label.configure(text=f"Turn {self._turn_count}")

        outer = ctk.CTkFrame(self._chat_frame, fg_color="transparent")
        outer.pack(fill="x", pady=5, padx=4)

        row = ctk.CTkFrame(outer, fg_color="transparent")
        row.pack(side="left" if is_agent else "right")

        if is_agent:
            self._make_avatar(row, "ث", C["accent"], "#1A3A6B", side="left")
        
        bubble_color = C["agent_bubble"] if is_agent else C["patient_bubble"]
        bubble = ctk.CTkFrame(row, fg_color=bubble_color, corner_radius=14)
        bubble.pack(side="left", padx=4)

        if not is_agent:
            self._make_avatar(row, "م", C["text2"], "#2D3561", side="right")

        # Name tag
        name_text = "ثمرہ" if is_agent else "مریض"
        name_color = C["accent"] if is_agent else C["text2"]
        ctk.CTkLabel(
            bubble, text=name_text,
            font=("Segoe UI", 9, "bold"), text_color=name_color
        ).pack(anchor="w", padx=14, pady=(9, 1))

        # Message text  
        ctk.CTkLabel(
            bubble, text=text,
            font=("Segoe UI", 12), text_color=C["text"],
            wraplength=480, justify="right"
        ).pack(anchor="e", padx=14, pady=(0, 9))

        # Timestamp
        ts = datetime.now().strftime("%H:%M")
        ctk.CTkLabel(
            outer, text=ts, font=("Segoe UI", 8), text_color="#1E293B"
        ).pack(side="left" if is_agent else "right", padx=52)

        # Scroll to bottom
        self.after(60, self._scroll_bottom)

    @staticmethod
    def _make_avatar(
        parent: ctk.CTkFrame, letter: str,
        text_color: str, bg: str, side: str
    ) -> None:
        av = ctk.CTkFrame(parent, fg_color=bg, width=36, height=36, corner_radius=18)
        av.pack(side=side, anchor="n", padx=3, pady=2)
        av.pack_propagate(False)
        ctk.CTkLabel(
            av, text=letter, font=("Segoe UI", 14, "bold"), text_color=text_color
        ).pack(expand=True)

    def _scroll_bottom(self) -> None:
        try:
            self._chat_frame._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass

    # ═══════════════════════════════════════════════════════════════
    # Status bar updates
    # ═══════════════════════════════════════════════════════════════

    def _set_status(self, state: str) -> None:
        label, color, dot = STATUS_MAP.get(
            state, ("Ready", C["idle"], "○")
        )
        self._status_lbl.configure(text=label, text_color=color)
        self._status_dot.configure(text=dot, text_color=color)
        self._badge.configure(
            text=f"● {state.capitalize()}", text_color=color
        )

    def _animate_dot(self) -> None:
        """Subtle pulsing for the status dot when listening."""
        if self._stop.is_set():
            return
        frames = ["◉", "○", "◌", "○"]
        # Only animate if actually listening
        current = self._status_lbl.cget("text")
        if "Listening" in current:
            self._ani_frame = (self._ani_frame + 1) % len(frames)
            self._status_dot.configure(text=frames[self._ani_frame])
        self.after(400, self._animate_dot)

    # ═══════════════════════════════════════════════════════════════
    # Patient info panel
    # ═══════════════════════════════════════════════════════════════

    def _update_patient_info(self, data: dict) -> None:
        filled = 0
        for json_key, urdu_lbl, eng_lbl, _icon in FIELDS:
            value = data.get(json_key, "").strip()
            if value and json_key in self._field_widgets:
                dot, val = self._field_widgets[json_key]
                dot.configure(text="✓", text_color=C["complete"])
                val.configure(text=value, text_color=C["text"])
                filled += 1

        self._fields_filled = filled
        self._progress_bar.set(filled / 6)
        self._progress_lbl.configure(text=f"{filled} / 6 fields collected")

    # ═══════════════════════════════════════════════════════════════
    # Agent thread + queue
    # ═══════════════════════════════════════════════════════════════

    def _start_agent(self) -> None:
        from agent import ReceptionistAgent

        q = self._q

        def cb(event: str):
            def _wrapper(payload=None):
                q.put((event, payload))
            return _wrapper

        callbacks = {
            "agent_msg":    cb("agent_msg"),
            "patient_msg":  cb("patient_msg"),
            "status":       cb("status"),
            "patient_data": cb("patient_data"),
        }

        self._agent = ReceptionistAgent(callbacks=callbacks)
        self._worker = threading.Thread(
            target=self._agent.run, daemon=True, name="agent-worker"
        )
        self._worker.start()

    def _poll_queue(self) -> None:
        """Drain the event queue every 50 ms on the main thread."""
        try:
            while True:
                event, payload = self._q.get_nowait()
                if event == "agent_msg" and payload:
                    self._add_bubble(payload, "agent")
                elif event == "patient_msg" and payload:
                    self._add_bubble(payload, "patient")
                elif event == "status" and payload:
                    self._set_status(payload)
                elif event == "patient_data" and payload:
                    self._update_patient_info(payload)
        except queue.Empty:
            pass

        if not self._stop.is_set():
            self.after(50, self._poll_queue)

    # ═══════════════════════════════════════════════════════════════
    # Window lifecycle
    # ═══════════════════════════════════════════════════════════════

    def _on_close(self) -> None:
        self._stop.set()
        self.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────

def launch_ui() -> None:
    app = ReceptionistUI()
    app.mainloop()
