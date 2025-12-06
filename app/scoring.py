# app/scoring.py
from typing import Dict

def compute_delivery_score(
    audio_features: Dict[str, float],
    emotion_scores: Dict[str, float],
    filler_count: int,
) -> float:
    """
    Compute a delivery score (0–100) based on:
    - clarity (onsets_per_sec, pause_ratio)
    - energy (rms)
    - confidence / nervousness (emotion heuristic)
    - filler word penalty
    """
    pause_ratio = audio_features.get("pause_ratio", 0.0)
    onsets_rate = audio_features.get("onsets_per_sec", 0.0)
    rms = audio_features.get("rms", 0.0)

    clarity = max(0.0, min(1.0, (onsets_rate / 4.0)))          # more articulation is better
    energy = max(0.0, min(1.0, rms * 10))                      # louder usually implies more presence
    confidence = emotion_scores.get("confidence", 0.5)
    nervousness = emotion_scores.get("nervousness", 0.0)

    filler_penalty = min(1.0, filler_count / 10.0)             # every ~10 fillers knocks you down

    score = (
        0.4 * clarity
        + 0.25 * energy
        + 0.25 * confidence
        - 0.05 * filler_penalty
        - 0.05 * nervousness
    )

    score = max(0.0, min(1.0, score))
    return round(score * 100, 2)

def compute_content_score(rubric: Dict) -> float:
    if "error" in rubric:
        return 50.0  # neutral if LLM parse failed
    keys = [
        "problem_clarity",
        "differentiation",
        "business_model",
        "market",
        "revenue",
        "competition",
    ]
    total = sum(float(rubric.get(k, 0)) for k in keys)
    max_total = 20.0 * len(keys)
    score = total / max_total if max_total > 0 else 0.0
    return round(score * 100, 2)

def decide_investment(delivery_score: float, content_score: float) -> str:
    """
    Very simple decision logic. You can tune thresholds.
    """
    if content_score >= 70 and delivery_score >= 60:
        return "Invest"
    if content_score >= 50 and delivery_score >= 40:
        return "Need More Info"
    return "Not Invest"
