import os
import pickle
import sqlite3
import tempfile
import re
import time
import secrets
import shutil
import random
from pathlib import Path
from difflib import SequenceMatcher

import numpy as np
import torch
import torchaudio
from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from speechbrain.inference.speaker import SpeakerRecognition
from speechbrain.inference.ASR import EncoderDecoderASR
import whisper
# from speechbrain.inference.separation import SepformerSeparation as separator

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load SpeechBrain models
# print("Loading speech enhancement model (Sepformer)...")
# enhancer = separator.from_hparams(
#     source="speechbrain/sepformer-whamr-enhancement",
#     savedir="pretrained_models/sepformer-whamr-enhancement",
#     run_opts={"device": device}
# )

print("Loading speaker recognition model...")
speaker_model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb",
    run_opts={"device": device}
)

print("Loading ASR model...")
# asr_model = EncoderDecoderASR.from_hparams(source="speechbrain/asr-crdnn-rnnlm-librispeech",
#  savedir="pretrained_models/asr-crdnn-rnnlm-librispeech",
#         run_opts={"device": device}
#         )
asr_model =whisper.load_model("base", device=device)

conn = sqlite3.connect("voice_auth.db", check_same_thread=False)
conn.execute("CREATE TABLE IF NOT EXISTS users (user_id TEXT PRIMARY KEY, passphrase TEXT)")
conn.commit()

# Storage folder for user recordings
RECORDINGS_DIR = Path("user_recordings")
RECORDINGS_DIR.mkdir(exist_ok=True)

sessions = {}
WORD_POOL = ["amber","rocket","silver","planet","forest","delta","matrix","window","quantum","velvet",
             "crystal","harbor","signal","winter","falcon","cobalt","magnet","banana","cipher","bridge"]


def normalize(text):
    return re.sub(r'[^a-z0-9 ]+', '', text.lower().strip())


def similarity(a, b):
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def to_wav(audio_bytes):
    """Convert webm/opus to 16k mono wav"""
    tmp_in = tempfile.NamedTemporaryFile(suffix=".webm", delete=False)
    tmp_in.write(audio_bytes)
    tmp_in.close()
    
    import subprocess
    tmp_out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_out.close()
    
    # Use ffmpeg to convert
    subprocess.run(
        f"ffmpeg -i {tmp_in.name} -acodec pcm_s16le -ar 16000 -ac 1 {tmp_out.name} -y",
        shell=True, capture_output=True, check=False
    )
    
    os.unlink(tmp_in.name)
    return tmp_out.name


def save_user_recording(user_id, filename, wav_path):
    """Store user recording"""
    user_dir = RECORDINGS_DIR / user_id
    user_dir.mkdir(exist_ok=True)
    dest = user_dir / filename
    shutil.copy(wav_path, dest)
    return str(dest)


def get_user_recordings(user_id):
    """Get all recordings for a user"""
    user_dir = RECORDINGS_DIR / user_id
    if not user_dir.exists():
        return []
    return sorted(list(user_dir.glob("challenge*.wav")))


def get_passphrase_references(user_id):
    """Get all passphrase reference recordings for a user"""
    user_dir = RECORDINGS_DIR / user_id
    if not user_dir.exists():
        return []
    return sorted(list(user_dir.glob("passphrase_ref_*.wav")))


def generate_random_phrases(num_phrases=5):
    """Generate random phrases from word pool, each with 3-5 words"""
    phrases = []
    for _ in range(num_phrases):
        num_words = random.randint(3, 5)
        phrase = " ".join(random.choices(WORD_POOL, k=num_words))
        phrases.append(phrase)
    return phrases

def transcribe(wav_path):
    """Convert speech to text using SpeechBrain ASR"""
    try:
        # result = asr_model.transcribe_file(wav_path)
        result = asr_model.transcribe(wav_path, language="en", fp16=(device == "cuda"))["text"]
        print(f"Transcription result: {result}")
        return result
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""


def compute_speaker_score(wav1_path, wav2_path):
    """Compute similarity score between two speaker recordings"""
    try:
        score, prediction = speaker_model.verify_files(wav1_path, wav2_path)
        return float(score), float(prediction)
    except Exception as e:
        print(f"Speaker similarity error: {e}")
        return 0.0, 0.0


@app.get("/health")
def health():
    return {"status": "ok", "device": device}


@app.post("/enroll/start")
async def enroll_start(user_id: str = Form(...)):
    if conn.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone():
        return {"enrollment_required": False, "user_id": user_id}

    challenge_id = secrets.token_urlsafe(12)
    prompts = [" ".join(random.sample(WORD_POOL, 4)) for _ in range(3)]
    sessions[challenge_id] = {"user_id": user_id, "prompts": prompts, "created_at": time.time()}

    return {"enrollment_required": True, "challenge_id": challenge_id, "user_id": user_id, "prompts": prompts}


@app.post("/enroll/check-challenge")
async def enroll_check_challenge(prompt: str = Form(...), file: UploadFile = File(...)):
    wav = to_wav(await file.read())
    spoken = transcribe(wav)
    os.unlink(wav)

    score = similarity(spoken, prompt)
    threshold = 0.60
    return {
        "matched": score >= threshold,
        "recognized": spoken,
        "expected": prompt,
        "score": round(score, 3),
        "threshold": threshold,
    }


@app.post("/enroll/complete")
async def enroll_complete(
    user_id: str = Form(...),
    challenge_id: str = Form(...),
    passphrase: str = Form(...),
    challenge_files: list[UploadFile] = File(...),
    passphrase_files: list[UploadFile] = File(...)
):
    session = sessions.get(challenge_id)
    if not session or session["user_id"] != user_id:
        raise HTTPException(400, "Invalid or expired session")

    # Store challenge recordings (these become training/reference)
    for i, file in enumerate(challenge_files):
        wav = to_wav(await file.read())
        save_user_recording(user_id, f"challenge_{i}.wav", wav)
        os.unlink(wav)

    # Store and verify multiple passphrase recordings
    passphrase_count = 0
    for i, file in enumerate(passphrase_files):
        wav = to_wav(await file.read())
        spoken = transcribe(wav)
        
        # Verify passphrase match using similarity scoring (less strict than exact match)
        score = similarity(spoken, passphrase)
        if score < 0.50:
            os.unlink(wav)
            raise HTTPException(400, f"Passphrase recording {i+1} mismatch. Heard: '{spoken}', similarity: {score:.2f}")
        
        # Store passphrase reference
        save_user_recording(user_id, f"passphrase_ref_{passphrase_count}.wav", wav)
        passphrase_count += 1
        os.unlink(wav)

    if passphrase_count == 0:
        raise HTTPException(400, "At least one passphrase recording required")

    # Save passphrase to DB
    conn.execute("INSERT OR REPLACE INTO users VALUES (?, ?)", (user_id, passphrase))
    conn.commit()
    del sessions[challenge_id]

    return {
        "status": "enrolled",
        "user_id": user_id,
        "passphrase": passphrase,
        "passphrase_references_stored": passphrase_count
    }


@app.get("/passphrase/{user_id}")
def get_passphrase(user_id: str):
    row = conn.execute("SELECT passphrase FROM users WHERE user_id=?", (user_id,)).fetchone()
    if not row:
        raise HTTPException(404, "User not found")
    return {"passphrase": row[0]}


@app.get("/verify/generate-phrases")
def generate_verification_phrases(user_id: str):
    """Generate 5 random phrases for user to choose from during verification"""
    row = conn.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone()
    if not row:
        raise HTTPException(404, "User not enrolled")
    
    phrases = generate_random_phrases(num_phrases=5)
    return {
        "user_id": user_id,
        "phrases": phrases,
        "instructions": "Choose one phrase to record for speaker verification"
    }


@app.post("/verify")    
async def verify(user_id: str = Form(...), chosen_phrase: str = Form(...), file: UploadFile = File(...)):
    """Verify user by speaker recognition against random phrase"""
    row = conn.execute("SELECT passphrase FROM users WHERE user_id=?", (user_id,)).fetchone()
    if not row:
        return {"authenticated": False, "reason": "not enrolled", "enrollment_required": True}

    # Convert incoming audio
    wav = to_wav(await file.read())
    spoken = transcribe(wav)
    
    # Verify they said the correct random phrase
    spoken = normalize(spoken) 
    chosen_phrase = normalize(chosen_phrase)
    phrase_match_score = similarity(spoken, chosen_phrase)
    phrase_matched = spoken == chosen_phrase or phrase_match_score >= 0.95

    print(f"Chosen phrase: '{chosen_phrase}'")
    print(f"Transcribed: '{spoken}'")
    print(f"Phrase match score: {phrase_match_score}")

    if not phrase_matched:
        os.unlink(wav)
        return {
            "authenticated": False,
            "reason": "phrase_mismatch",
            "transcribed": spoken,
            "expected_phrase": chosen_phrase,
            "phrase_match_score": round(phrase_match_score, 3)
        }

    # Check speaker match against all stored passphrase references
    passphrase_refs = get_passphrase_references(user_id)
    if not passphrase_refs:
        os.unlink(wav)
        return {"authenticated": False, "reason": "no passphrase references enrolled"}

    # Verify speaker against each passphrase reference, collect detailed scores
    comparison_results = []
    scores = []
    predictions = []
    user_recordings = get_user_recordings(user_id)
    recordings = passphrase_refs + user_recordings
    
    for ref_idx, ref_wav in enumerate(recordings):
        score, prediction = compute_speaker_score(wav, str(ref_wav))
        scores.append(score)
        predictions.append(prediction)
        comparison_results.append({
            "reference_index": ref_idx,
            "speaker_score": round(score, 3),
            "prediction_score": prediction
        })
    print(predictions)

    os.unlink(wav)

    # Calculate average scores
    avg_speaker_score = float(np.mean(scores)) if scores else 0.0
    avg_prediction_score = float(np.mean(predictions)) if predictions else 0.0
    
    # More accurate decision: both speaker and prediction scores
    speaker_threshold = 0.6
    prediction_threshold = 0.50
    authenticated = (avg_speaker_score > speaker_threshold) and (avg_prediction_score > prediction_threshold)

    return {
        "authenticated": authenticated,
        "phrase_matched": phrase_matched,
        "phrase_match_score": round(phrase_match_score, 3),
        "speaker_authentication": {
            "avg_speaker_score": round(avg_speaker_score, 3),
            "avg_prediction_score": round(avg_prediction_score, 3),
            "speaker_threshold": speaker_threshold,
            "prediction_threshold": prediction_threshold,
            "comparison_details": comparison_results
        },
        "transcribed": spoken,
        "reason": "authenticated" if authenticated else "speaker_verification_failed" if not (avg_speaker_score > speaker_threshold) else "prediction_check_failed"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
