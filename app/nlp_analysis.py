# app/nlp_analysis.py
from typing import Dict, Any
import json
import re

from openai import OpenAI
from .config import OPENAI_API_KEY, LLM_MODEL, MAX_TRANSCRIPT_CHARS

_client = None

def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client

def call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 600) -> str:
    client = get_client()
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_completion_tokens=max_tokens,
        temperature=0.3,
    )
    return resp.choices[0].message.content

def evaluate_business_rubric(transcript: str) -> Dict[str, Any]:
    """
    Ask the LLM to grade the pitch on 6 business criteria.
    Each from 0 to 20. Returns a dict with numeric fields + notes.
    """
    truncated = transcript[:MAX_TRANSCRIPT_CHARS]

    system = "You are an expert startup investor evaluating founder pitches."
    user = f"""
Evaluate the following pitch transcript.

Score each of these criteria from 0 to 20:
- problem_clarity
- differentiation
- business_model
- market
- revenue
- competition

Then add a short 'notes' field describing overall strengths and weaknesses.

Return ONLY a JSON object like:
{{
  "problem_clarity": int,
  "differentiation": int,
  "business_model": int,
  "market": int,
  "revenue": int,
  "competition": int,
  "notes": "string"
}}

Transcript:
\"\"\"{truncated}\"\"\"
"""
    raw = call_llm(system, user)

    try:
        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            raise ValueError("No JSON object found")
        parsed = json.loads(match.group(0))
        return parsed
    except Exception:
        return {"error": "parse_error", "raw": raw}

def detect_pitch_structure(transcript: str) -> Any:
    """
    Ask LLM to label each sentence with a pitch section:
    Hook, Problem, Solution, Business Model, Competition, Ask, or Other.
    """
    truncated = transcript[:MAX_TRANSCRIPT_CHARS]

    system = "You are analyzing the structure of a startup pitch."
    user = f"""
Split the transcript into sentences.

For each sentence, assign a label from:
["Hook","Problem","Solution","Business Model","Competition","Ask","Other"].

Return ONLY a JSON list, like:
[
  {{"text": "...", "label": "Hook"}},
  {{"text": "...", "label": "Problem"}},
  ...
]

Transcript:
\"\"\"{truncated}\"\"\"
"""
    raw = call_llm(system, user, max_tokens=900)
    try:
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            raise ValueError("No JSON list found")
        return json.loads(match.group(0))
    except Exception:
        return {"structure_raw": raw}
