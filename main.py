"""
main.py — Entry point for the Urdu Medical Receptionist Agent.

Usage
-----
    python main.py              # Launch GUI (default)
    python main.py --no-ui      # Terminal-only mode
    python main.py --calibrate  # Terminal mode + mic calibration
"""

from __future__ import annotations

import sys

# ── Windows asyncio fix (keep for any edge-tts leftovers) ────────────────────
if sys.platform == "win32":
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def main() -> None:
    no_ui    = "--no-ui"    in sys.argv
    calibrate = "--calibrate" in sys.argv

    if no_ui or calibrate:
        # Terminal-only fallback
        from agent import ReceptionistAgent
        agent = ReceptionistAgent(calibrate_mic=calibrate)
        agent.run()
    else:
        # Attractive GUI mode (default)
        from ui import launch_ui
        launch_ui()


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
