"""
NutriScan AI - Calorie Predictor
Entry point for the Raspberry Pi 5 application.
Launches a fullscreen PySide6 app with camera preview and Gemini-powered food analysis.

Usage:
    export GEMINI_API_KEY="your-api-key"
    python main.py

On Raspberry Pi 5 with Pi Camera (if OpenCV fallback fails):
    libcamerify python main.py
"""

import sys
import os

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from ui_app import CalorieApp
from config import GEMINI_API_KEY


def main():
    # Warn if no API key
    if not GEMINI_API_KEY:
        print("=" * 60)
        print("  WARNING: GEMINI_API_KEY environment variable not set!")
        print("  Run: export GEMINI_API_KEY=\"your-api-key\"")
        print("  The app will start but scanning will fail.")
        print("=" * 60)

    # High-DPI support (helps on some displays)
    os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")

    app = QApplication(sys.argv)
    app.setApplicationName("NutriScan AI")

    # Global font fallback
    app.setStyleSheet("""
        * {
            font-family: 'Segoe UI', 'Ubuntu', 'Noto Sans', 'DejaVu Sans', sans-serif;
        }
    """)

    window = CalorieApp()

    # Check if running on Raspberry Pi (small display) -> go fullscreen
    screen = app.primaryScreen()
    if screen:
        size = screen.size()
        if size.width() <= 800 and size.height() <= 480:
            window.showFullScreen()
        else:
            window.show()
    else:
        window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
