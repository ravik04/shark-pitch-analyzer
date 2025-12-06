# 🦈 Shark Tank Pitch Analyzer

A Streamlit-based AI application that analyzes a spoken pitch across **delivery quality**, **business viability**, and generates immersive feedback from a panel of **virtual Shark Tank-style investors**.

This project implements a complete **multimodal AI evaluation pipeline**:
- Audio → Speech → Business Logic → Investor Feedback → Final Verdict

---

## 🚀 Key Features

### ✅ 1. Voice & Tone Analysis (Pipeline 1)
- Pitch, energy, pace, pauses
- Filler word detection
- Emotional heuristics (confidence, nervousness, enthusiasm)
- Final **Delivery Score (0–100)**

### ✅ 2. Content & Business Logic Analysis (Pipeline 2)
- Automatic speech transcription (local Whisper)
- NLP-based business evaluation:
  - Problem clarity
  - Differentiation
  - Business model
  - Market opportunity
  - Revenue logic
  - Competition awareness
- **Business Viability Score (0–100)**
- Pitch structure detection:
  - Hook → Problem → Solution → Ask

### ✅ 3. Virtual Shark Panel
Three AI investor personas:
- 🦈 The Visionary — Market & innovation focus  
- 🦈 The Finance Shark — Revenue & unit economics focus  
- 🦈 The Customer Advocate — Problem & product–market fit focus  

Each shark provides:
- Critique
- 3 actionable suggestions
- Verdict: **Invest / Not Invest / Need More Info**

### ✅ 4. Final Recommendation Engine
Combines delivery + content scores to generate the final decision.

---

## 🧠 Tech Stack

- **Frontend**: Streamlit  
- **Audio Processing**: Librosa, SoundFile, NumPy  
- **Speech Recognition**: Local Whisper (`openai-whisper`)  
- **NLP & LLM Reasoning**: OpenAI API  
- **Emotion & Signal Analysis**: Heuristics + acoustic features  

---

## 📁 Project Structure
```bash
shark-pitch-analyzer/
├── venv/
├── main.py
├── requirements.txt
└── app/
  ├── init.py
  ├── config.py
  ├── asr.py
  ├── audio_features.py
  ├── nlp_analysis.py
  ├── scoring.py
  └── sharks.py
```


## ▶️ How to Run Locally

### 1️⃣ Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate
```
### 2️⃣ Install Dependencies
Copy code
```bash
pip install -r requirements.txt
```
3️⃣ Set API Key (for LLM features)
Create a .env file in the root:
```bash
env
```
Copy code
```bash
OPENAI_API_KEY=your_api_key_here
```
4️⃣ Run the App
bash
Copy code
```bash
streamlit run main.py
```
### 🎤 Input Format
Supported audio formats: WAV / MP3 / M4A

Recommended length: 30–120 seconds

Should be a spoken startup pitch

### 📊 Output
✅ Transcript

✅ Audio delivery metrics

✅ Emotion & filler analysis

✅ Business rubric breakdown

✅ Pitch structure mapping

✅ Shark panel feedback

✅ Final Invest / Not Invest / Need More Info verdict

