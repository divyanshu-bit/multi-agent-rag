import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(override=True)

# Normalize Gemini API key if GEMINI_API_KEY is supplied instead of GOOGLE_API_KEY
if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
