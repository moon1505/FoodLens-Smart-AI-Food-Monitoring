"""
Configuration for the Calorie Predictor App.
Stores API keys, display constants, and the Gemini prompt template.
"""

import os

# ── Gemini API ──────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")  # Set via: export GEMINI_API_KEY="AIza..."
GEMINI_MODEL = "gemini-2.5-flash"

# ── Display ─────────────────────────────────────────────────────────────────
DISPLAY_WIDTH = 800
DISPLAY_HEIGHT = 480

# ── Camera ──────────────────────────────────────────────────────────────────
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS_DELAY_MS = 33  # ~30 FPS

# ── Gemini Prompt ───────────────────────────────────────────────────────────
GEMINI_PROMPT = (
    "You are a professional nutritionist AI. Analyze this food image carefully.\n"
    "Identify all visible food items on the plate/tray.\n"
    "Estimate the total serving size, calories (kcal), and macronutrients "
    "(protein, carbohydrates, and fat in grams).\n"
    "Rate the overall healthiness on a scale of 1-100 (100 = extremely healthy).\n"
    "Provide a brief health insight (max 100 characters).\n"
    "Give a confidence score from 0-100 for your estimation.\n\n"
    "Your response MUST be valid JSON matching this exact schema:\n"
    "{\n"
    '  "food_name": "Name of the food(s)",\n'
    '  "serving": "Estimated portion size",\n'
    '  "calories": 350,\n'
    '  "protein": 15,\n'
    '  "carbs": 40,\n'
    '  "fat": 12,\n'
    '  "health_score": 75,\n'
    '  "insight": "Brief health insight here",\n'
    '  "confidence": 85\n'
    "}\n"
)

# ── Color Palette ───────────────────────────────────────────────────────────
COLORS = {
    "bg_dark": "#0f1923",
    "bg_card": "#1a2736",
    "bg_card_light": "#243447",
    "accent_blue": "#00d4ff",
    "accent_green": "#00e676",
    "accent_orange": "#ff9100",
    "accent_red": "#ff5252",
    "accent_purple": "#b388ff",
    "text_primary": "#f0f4f8",
    "text_secondary": "#8899aa",
    "text_muted": "#556677",
    "protein_color": "#00e676",
    "carbs_color": "#ffab40",
    "fat_color": "#ff5252",
    "border": "#2a3a4a",
}
# API Settings
API_MAX_RETRIES = 3
API_TIMEOUT = 30
MAX_IMAGE_SIZE = (1024, 1024)
