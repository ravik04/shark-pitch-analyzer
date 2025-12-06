# main.py (or streamlit_app.py)

import io
from pathlib import Path

import streamlit as st

from app.config import OPENAI_API_KEY, FILLER_WORDS
from app.asr import transcribe_audio_local
from app.audio_features import compute_audio_features, estimate_emotion_heuristic
from app.nlp_analysis import evaluate_business_rubric, detect_pitch_structure
from app.scoring import (
    compute_delivery_score,
    compute_content_score,
    decide_investment,
)
from app.sharks import generate_shark_feedback

# ---------- Basic checks ----------
st.set_page_config(page_title="Shark Tank Pitch Analyzer", layout="wide")

st.title("🦈 Shark Tank Pitch Analyzer")
st.write(
    "Upload a pitch audio file, and this app will analyze your "
    "**delivery**, **business content**, and generate feedback from a panel "
    "of virtual sharks."
)

if not OPENAI_API_KEY:
    st.warning(
        "OPENAI_API_KEY is not set. NLP analysis and shark feedback will fail "
        "until you configure it in your environment or a .env file."
    )

# ---------- File upload (WAV only to avoid ffmpeg/pydub) ----------
uploaded_file = st.file_uploader(
    "Upload your pitch audio", 
    type=["wav", "mp3", "m4a"]
)

if uploaded_file is not None:
    # Play the uploaded audio
    st.audio(uploaded_file, format="audio/wav")

    analyze = st.button("Analyze this pitch")

    if analyze:
        with st.spinner("Processing audio..."):
            # Create tmp directory
            temp_dir = Path("tmp")
            temp_dir.mkdir(exist_ok=True)

            # Read file bytes
            raw_bytes = uploaded_file.read()

            # Save directly as WAV without using pydub or ffmpeg
            # We assume file is already valid WAV since we enforce type=["wav"]
            wav_path = temp_dir / "input.wav"
            with open(wav_path, "wb") as f:
                f.write(raw_bytes)

            # 1. Transcription (Whisper local)
            try:
                asr_result = transcribe_audio_local(str(wav_path))
                transcript = asr_result.get("text", "").strip()
            except Exception as e:
                st.error(f"Transcription failed: {e}")
                transcript = ""

            # 2. Audio features
            try:
                audio_features = compute_audio_features(str(wav_path))
            except Exception as e:
                st.error(f"Audio feature extraction failed: {e}")
                audio_features = {}

            # 3. Filler words
            low_txt = transcript.lower()
            filler_count = sum(low_txt.count(w) for w in FILLER_WORDS)

            # 4. Emotion heuristic
            emotion = (
                estimate_emotion_heuristic(audio_features)
                if audio_features
                else {}
            )

            # 5. Delivery score
            delivery_score = compute_delivery_score(
                audio_features, emotion, filler_count
            )

            # 6. Business content rubric (LLM)
            rubric = (
                evaluate_business_rubric(transcript)
                if transcript
                else {"error": "no_transcript"}
            )
            content_score = compute_content_score(rubric)

            # 7. Pitch structure (LLM)
            structure = (
                detect_pitch_structure(transcript) if transcript else {}
            )

            # 8. Derive strengths / weaknesses from rubric
            strengths, weaknesses = [], []
            if "error" not in rubric:
                for k, v in rubric.items():
                    if k in ("notes",):
                        continue
                    try:
                        v_num = float(v)
                    except Exception:
                        continue
                    if v_num >= 14:
                        strengths.append(k)
                    elif v_num <= 7:
                        weaknesses.append(k)

            # 9. Final decision
            final_decision = decide_investment(
                delivery_score, content_score
            )

            # 10. Shark panel feedback
            sharks = generate_shark_feedback(
                transcript=transcript,
                delivery_score=delivery_score,
                content_score=content_score,
                rubric=rubric,
                strengths=strengths,
                weaknesses=weaknesses,
            )

        # ----------- Display results -----------
        st.success("Analysis complete.")

        # Top metrics
        s1, s2, s3 = st.columns(3)
        s1.metric("Delivery score", f"{delivery_score:.1f}")
        s2.metric("Content score", f"{content_score:.1f}")
        s3.metric("Final decision", final_decision)

        st.markdown("---")
        col_t, col_f = st.columns([2, 1])

        # Transcript
        with col_t:
            st.subheader("Transcript")
            if transcript:
                st.text_area(
                    "Pitch transcript",
                    value=transcript,
                    height=260
                )
            else:
                st.write("_No transcript available_")

        # Audio / delivery features
        with col_f:
            st.subheader("Audio delivery signals")
            if audio_features:
                st.write("**Core features**")
                for k, v in audio_features.items():
                    if isinstance(v, float):
                        st.write(f"- **{k}**: {v:.4f}")
                    else:
                        st.write(f"- **{k}**: {v}")
            st.write("**Emotion heuristic**")
            st.json(emotion)
            st.write("**Filler words detected:**", filler_count)

        st.markdown("---")
        st.subheader("Business rubric")
        st.json(rubric)

        st.subheader("Pitch structure (first 15 elements)")
        if isinstance(structure, list):
            for item in structure[:15]:
                label = item.get("label", "Unknown")
                text = item.get("text", "")
                short = (text[:180] + "…") if len(text) > 180 else text
                st.write(f"- **{label}** — {short}")
        else:
            st.write(structure)

        st.markdown("---")
        st.subheader("Shark panel feedback")
        for shark in sharks:
            st.markdown(f"### 🦈 {shark.get('persona', 'Shark')}")
            st.markdown(f"**Critique**: {shark.get('critique', '')}")
            if shark.get("suggestions"):
                st.markdown("**Suggestions:**")
                for i, sug in enumerate(shark["suggestions"], start=1):
                    st.write(f"{i}. {sug}")
            st.markdown(
                f"**Verdict**: {shark.get('verdict', 'Need More Info')} "
                f"— {shark.get('justification','')}"
            )
            st.markdown("---")

else:
    st.info("Upload a WAV audio file to start the analysis.")
