import os
import shutil
import sqlite3
import tempfile
import re
import time
import secrets
from difflib import SequenceMatcher
from pathlib import Path

import torch
from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydub import AudioSegment
from speechbrain.inference.speaker import SpeakerRecognition
import whisper

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

verifier = SpeakerRecognition.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir="pretrained_models/spkrec-ecapa-voxceleb", run_opts={"device": device})
asr_model = whisper.load_model("base", device=device)

conn = sqlite3.connect("voice_auth_1.db", check_same_thread=False)
conn.execute("CREATE TABLE IF NOT EXISTS users (user_id TEXT PRIMARY KEY, passphrase TEXT)")
conn.commit()

# Storage folder for user voice recordings
RECORDINGS_DIR = Path("user_recordings")
RECORDINGS_DIR.mkdir(exist_ok=True)

# In-memory enrollment sessions
sessions = {}

WORD_POOL = ["amber","rocket","silver","planet","forest","delta","matrix","window","quantum","velvet",
             "crystal","harbor","signal","winter","falcon","cobalt","magnet","banana","cipher","bridge"]

def normalize(text):
    return re.sub(r'[^a-z0-9 ]+', '', text.lower().strip())

def similarity(a, b):
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()

def to_wav(audio_bytes):
    tmp_in = tempfile.NamedTemporaryFile(suffix=".webm", delete=False)
    tmp_in.write(audio_bytes)
    tmp_in.close()
    audio = AudioSegment.from_file(tmp_in.name).set_frame_rate(16000).set_channels(1).set_sample_width(2)
    tmp_out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    audio.export(tmp_out.name, format="wav")
    tmp_out.close()
    os.unlink(tmp_in.name)
    return tmp_out.name

def transcribe(wav_path):
    return asr_model.transcribe(wav_path, fp16=(device == "cuda"))["text"]

def save_user_recording(user_id, filename, wav_path):
    """Store user recording"""
    user_dir = RECORDINGS_DIR / user_id
    user_dir.mkdir(exist_ok=True)
    dest = user_dir / filename
    shutil.copy(wav_path, dest)
    return str(dest)

def get_user_recordings(user_id):
    """Get all voice recordings for a user (for training/reference)"""
    user_dir = RECORDINGS_DIR / user_id
    if not user_dir.exists():
        return []
    return sorted(list(user_dir.glob("*.wav")))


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
    if similarity(spoken, passphrase) < 0.6:
        os.unlink(wav)
        raise HTTPException(400, f"Passphrase recording did not match. Heard: '{spoken}'")
    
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
    wav = to_wav(await file.read())
    spoken = transcribe(wav)
    passphrase_score = similarity(spoken, passphrase)

    if passphrase_score < 0.6:
        os.unlink(wav)
        return {"authenticated": False, "reason": "passphrase_mismatch", "transcribed": spoken, "passphrase_score": round(passphrase_score, 3)}

    # Check speaker match against stored recordings
    user_recordings = get_user_recordings(user_id)
    if not user_recordings:
        os.unlink(wav)
        return {"authenticated": False, "reason": "no reference recordings"}

    # Compare against stored recordings using verify_files
    scores = []
    for ref_wav in user_recordings:
        score, prediction = verifier.verify_files(str(ref_wav), wav)
        scores.append(float(score))
    
    avg_score = sum(scores) / len(scores) if scores else 0.0
    os.unlink(wav)

    threshold = 0.76
    authenticated = avg_score > threshold

    return {
        "authenticated": authenticated,
        "score": round(avg_score, 3),
        "threshold": threshold,
        "transcribed": spoken,
        "passphrase_score": round(passphrase_score, 3)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
