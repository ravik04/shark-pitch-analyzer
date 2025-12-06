# app/config.py
import os
from dotenv import load_dotenv

# Load values from .env if present
load_dotenv()

# OpenAI API key (set this in your environment or .env file)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Model for text analysis (LLM)
# You can change this to any chat-capable model you have access to
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")

# Whisper model size for local transcription
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "base")

# Filler words to detect in speech
FILLER_WORDS = ["um", "uh", "like", "you know", "actually", "basically", "so"]

# Max transcript length to send to LLM (for safety)
MAX_TRANSCRIPT_CHARS = 6000
