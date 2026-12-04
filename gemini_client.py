
"""
Gemini API Client for Food Analysis
Uses gemini-2.5-flash-lite - best free tier model with 1,000 RPD
"""
from PySide6.QtCore import QObject, Signal, QRunnable
import base64
import json
import time
import logging
import cv2
from io import BytesIO
from PIL import Image
import google.generativeai as genai

from config import GEMINI_API_KEY, GEMINI_MODEL, API_MAX_RETRIES, API_TIMEOUT, MAX_IMAGE_SIZE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Optimized prompt for structured JSON response
FOOD_ANALYSIS_PROMPT = """Analyze this food image and provide nutritional information.
Identify the food item(s) and estimate calories and macronutrients.

Respond ONLY in this exact JSON format (no markdown, no code blocks):
{
    "food_name": "Name of the dish/food",
    "confidence": "high|medium|low",
    "calories": number,
    "protein_g": number,
    "carbs_g": number,
    "fat_g": number,
    "serving_size": "estimated serving (e.g., '1 plate', '1 bowl')",
    "notes": "Brief note about ingredients or preparation method"
}

Guidelines:
- calories: Total estimated calories
- protein_g: Protein in grams
- carbs_g: Carbohydrates in grams  
- fat_g: Fat in grams
- Be realistic with estimations. When uncertain, provide reasonable ranges.
- If multiple items are visible, analyze the main dish.
"""


def setup_gemini():
    """Configure the Gemini API with the provided key."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY not set. Set it as an environment variable.")
    genai.configure(api_key=GEMINI_API_KEY)
    logger.info(f"Gemini configured with model: {GEMINI_MODEL}")


def resize_image(image: Image.Image, max_size: tuple = MAX_IMAGE_SIZE) -> Image.Image:
    """Resize image to reduce API payload size while maintaining quality."""
    image.thumbnail(max_size, Image.LANCZOS)
    return image


def image_to_base64(image: Image.Image) -> str:
    """Convert PIL Image to base64 string for API."""
    buffered = BytesIO()
    image.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def parse_response(text: str) -> dict:
    """Parse and clean the JSON response from Gemini."""
    text = text.strip()
    
    # Remove markdown code blocks if present
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    
    text = text.strip()
    
    try:
        result = json.loads(text)
        # Validate required fields
        required = ["food_name", "calories", "protein_g", "carbs_g", "fat_g"]
        for field in required:
            if field not in result:
                result[field] = 0 if field != "food_name" else "Unknown Food"
        return result
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON response: {e}\nResponse: {text}")
        # Fallback extraction
        return {
            "food_name": "Could not parse",
            "confidence": "low",
            "calories": 0,
            "protein_g": 0,
            "carbs_g": 0,
            "fat_g": 0,
            "serving_size": "unknown",
            "notes": "Failed to parse API response"
        }


def analyze_food(image: Image.Image) -> dict:
    """
    Send food image to Gemini API and get nutritional analysis.
    
    Args:
        image: PIL Image object from camera
        
    Returns:
        dict with food_name, calories, protein_g, carbs_g, fat_g, etc.
    """
    setup_gemini()
    
    # Resize image for faster upload
    resized = resize_image(image)
    
    # Convert to base64
    img_b64 = image_to_base64(resized)
    
    # Initialize model
    model = genai.GenerativeModel(GEMINI_MODEL)
    
    # Create message with image
    message = [
        {
            "role": "user",
            "parts": [
                {"text": FOOD_ANALYSIS_PROMPT},
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": img_b64
                    }
                }
            ]
        }
    ]
    
    # Retry logic for reliability
    for attempt in range(API_MAX_RETRIES):
        try:
            logger.info(f"Sending request to Gemini (attempt {attempt + 1}/{API_MAX_RETRIES})...")
            
            response = model.generate_content(
                message,
                generation_config=genai.GenerationConfig(
                  temperature=0.2,
                  max_output_tokens=1024,
                   response_mime_type="application/json"
),
                request_options={"timeout": API_TIMEOUT}
            )
            print("FINISH REASON:", response.candidates[0].finish_reason)

            response = model.generate_content(
                message,
                generation_config=genai.GenerationConfig(
                    temperature=0.2,
                    max_output_tokens=1024,
                    response_mime_type="application/json"
                ),
                request_options={"timeout": API_TIMEOUT}
            )

            result = parse_response(response.text)
            logger.info(f"Analysis complete: {result.get('food_name', 'Unknown')}")
            return result

            result = parse_response(response.text)
            logger.info(f"Analysis complete: {result.get('food_name', 'Unknown')}")
            return result
            
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1} failed: {e}")
            if attempt < API_MAX_RETRIES - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                logger.info(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                logger.error("All retry attempts exhausted")
                return {
                    "food_name": "Analysis Failed",
                    "confidence": "low",
                    "calories": 0,
                    "protein_g": 0,
                    "carbs_g": 0,
                    "fat_g": 0,
                    "serving_size": "unknown",
                    "notes": f"API Error: {str(e)}"
                }
class GeminiResultSignals(QObject):
    success = Signal(dict)
    error = Signal(str)


class GeminiScanWorker(QRunnable):
    def __init__(self, frame_bgr, image_path=""):
        super().__init__()
        self.frame_bgr = frame_bgr
        self.image_path = image_path
        self.signals = GeminiResultSignals()

    def run(self):
        try:
            rgb = cv2.cvtColor(self.frame_bgr, cv2.COLOR_BGR2RGB)

            image = Image.fromarray(rgb)

            result = analyze_food(image)

            mapped = {
                "food_name": result.get("food_name", "Unknown"),
                "confidence": result.get("confidence", 0),
                "calories": result.get("calories", 0),

                "protein": result.get("protein_g", 0),
                "carbs": result.get("carbs_g", 0),
                "fat": result.get("fat_g", 0),

                "health_score": 75,
                "insight": result.get("notes", "")
            }

            self.signals.success.emit(mapped)

        except Exception as e:
            self.signals.error.emit(str(e))
