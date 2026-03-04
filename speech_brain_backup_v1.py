import os
import pickle
import sqlite3
import tempfile
import re
import time
import secrets
import shutil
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
    return sorted(list(user_dir.glob("*.wav")))

def transcribe(wav_path):
    """Convert speech to text using SpeechBrain ASR"""
    try:
        # result = asr_model.transcribe_file(wav_path)
        result = asr_model.transcribe(wav_path, fp16=(device == "cuda"))["text"]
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
    prompts = [" ".join(secrets.choice(WORD_POOL) for _ in range(4)) for _ in range(3)]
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
    passphrase_file: UploadFile = File(...)
):
    session = sessions.get(challenge_id)
    if not session or session["user_id"] != user_id:
        raise HTTPException(400, "Invalid or expired session")

    # Store challenge recordings (these become training/reference)
    for i, file in enumerate(challenge_files):
        wav = to_wav(await file.read())
        save_user_recording(user_id, f"challenge_{i}.wav", wav)
        os.unlink(wav)

    # Store and verify passphrase
    wav = to_wav(await passphrase_file.read())
    spoken = transcribe(wav)
    
    # Check passphrase match
    if normalize(spoken) != normalize(passphrase):
        os.unlink(wav)
        raise HTTPException(400, f"Passphrase mismatch. Heard: '{spoken}'")
    
    # Store passphrase recording
    save_user_recording(user_id, "passphrase_ref.wav", wav)
    os.unlink(wav)

    # Save passphrase to DB
    conn.execute("INSERT OR REPLACE INTO users VALUES (?, ?)", (user_id, passphrase))
    conn.commit()
    del sessions[challenge_id]

    return {"status": "enrolled", "user_id": user_id, "passphrase": passphrase}


@app.get("/passphrase/{user_id}")
def get_passphrase(user_id: str):
    row = conn.execute("SELECT passphrase FROM users WHERE user_id=?", (user_id,)).fetchone()
    if not row:
        raise HTTPException(404, "User not found")
    return {"passphrase": row[0]}


@app.post("/verify")
async def verify(user_id: str = Form(...), file: UploadFile = File(...)):
    row = conn.execute("SELECT passphrase FROM users WHERE user_id=?", (user_id,)).fetchone()
    if not row:
        return {"authenticated": False, "reason": "not enrolled", "enrollment_required": True}

    passphrase = row[0]
    
    # Convert incoming audio
    wav = to_wav(await file.read())
    spoken = transcribe(wav)
    
    # Check passphrase text match
    passphrase_match = normalize(spoken) == normalize(passphrase)
    print(f"Passphrase expected: '{passphrase}'")
    print(f"Transcribed: '{spoken}'")

    if not passphrase_match:
        os.unlink(wav)
        return {
            "authenticated": False,
            "reason": "passphrase_mismatch",
            "transcribed": spoken,
            "passphrase_match": False
        }

    # Check speaker match against stored recordings
    user_recordings = get_user_recordings(user_id)
    if not user_recordings:
        os.unlink(wav)
        return {"authenticated": False, "reason": "no reference recordings"}

    # Compare against passphrase reference or challenge recordings
    scores = []
    predictions = []
    for ref_wav in user_recordings:
        score, prediction = compute_speaker_score(wav, str(ref_wav))
        scores.append(score)
        predictions.append(prediction)

    avg_score = float(np.mean(scores)) if scores else 0.0
    avg_prediction = float(np.mean(predictions)) if predictions else 0.0
    os.unlink(wav)

    threshold = 0.70
    authenticated = avg_score > threshold or avg_prediction > 0.5

    return {
        "authenticated": authenticated,
        "speaker_score": round(avg_score, 3),
        "authenticate": authenticated,
        "threshold": threshold,
        "transcribed": spoken,
        "passphrase_match": passphrase_match,
        "avg_prediction": round(avg_prediction, 3),
        "reason": "authenticated" if authenticated else "speaker_mismatch"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
