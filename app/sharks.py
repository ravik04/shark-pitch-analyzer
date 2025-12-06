# app/sharks.py
from typing import List, Dict, Any
import json
from openai import OpenAI
from .config import OPENAI_API_KEY, LLM_MODEL, MAX_TRANSCRIPT_CHARS

_client = None

def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client

SHARK_PERSONAS = [
    {
        "name": "The Visionary",
        "focus": "market potential, innovation, and long-term upside",
        "tone": "big-picture, optimistic but grounded",
    },
    {
        "name": "The Finance Shark",
        "focus": "unit economics, margins, and revenue model realism",
        "tone": "direct, numbers-first, skeptical of vague claims",
    },
    {
        "name": "The Customer Advocate",
        "focus": "problem clarity, user pain, and product-market fit",
        "tone": "customer-obsessed, clear and practical",
    },
]

def generate_shark_feedback(
    transcript: str,
    delivery_score: float,
    content_score: float,
    rubric: Dict[str, Any],
    strengths: List[str],
    weaknesses: List[str],
) -> List[Dict[str, Any]]:
    """
    For each persona, ask LLM to generate:
    - critique paragraph
    - 3 actionable suggestions
    - verdict (Invest / Not Invest / Need More Info)
    """
    truncated = transcript[:MAX_TRANSCRIPT_CHARS]
    client = get_client()
    outputs: List[Dict[str, Any]] = []

    for persona in SHARK_PERSONAS:
        system = f"""
You are {persona['name']}, an investor on a Shark Tank-style show.
You focus on: {persona['focus']}.
Your tone is: {persona['tone']}.
Keep feedback concise and practical.
"""
        user = f"""
You are reviewing a founder pitch.

Inputs:
- Delivery score: {delivery_score} (0–100)
- Content score: {content_score} (0–100)
- Rubric: {json.dumps(rubric, ensure_ascii=False)}
- Strengths: {strengths}
- Weaknesses: {weaknesses}

Pitch transcript:
\"\"\"{truncated}\"\"\"

Tasks:
1. Write a short critique (2–4 sentences) in your persona voice.
2. Give a numbered list of exactly 3 actionable suggestions.
3. Give a verdict: one of ["Invest", "Not Invest", "Need More Info"] + 1-line justification.

Return ONLY JSON with:
{{
  "persona": "{persona['name']}",
  "critique": "string",
  "suggestions": ["string", "string", "string"],
  "verdict": "Invest | Not Invest | Need More Info",
  "justification": "string"
}}
"""
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.6,
            max_completion_tokens=500,
        )
        content = resp.choices[0].message.content

        # Try parsing JSON; if it fails, store raw
        try:
            parsed = json.loads(content)
            outputs.append(parsed)
        except Exception:
            outputs.append(
                {
                    "persona": persona["name"],
                    "critique": content,
                    "suggestions": [],
                    "verdict": "Need More Info",
                    "justification": "Automatic fallback because JSON parsing failed.",
                }
            )
    return outputs
