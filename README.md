# Voice Authentication System

A secure, multi-factor voice authentication system using speaker recognition and automatic speech recognition (ASR) to verify user identity through voice biometrics and passphrase verification.

## Overview

This system implements a two-factor voice authentication mechanism that combines:
1. **Speaker Recognition** - Biometric verification using voice characteristics
2. **Passphrase Verification** - Content verification through speech-to-text transcription

The system provides both enrollment (registration) and verification (authentication) capabilities through a web interface.

## System Architecture

### Components

#### 1. **Backend API** (`speech_brain.py`)
- **Framework**: FastAPI
- **Models Used**:
  - **Speaker Recognition**: SpeechBrain ECAPA-TDNN (VoxCeleb pre-trained)
  - **ASR**: OpenAI Whisper (base model)
- **Database**: SQLite for user passphrase storage
- **Storage**: File-based storage for voice recordings

#### 2. **Frontend** (`index.html`)
- Single-page web application
- Real-time audio recording using Web Audio API
- Interactive UI with enrollment and verification tabs
- Live feedback and progress tracking

#### 3. **Alternative Backend** (`app.py`)
- Simplified version with fewer passphrase recordings (1 vs 3)
- Same core functionality with streamlined enrollment

---

## Authentication Flow

### Enrollment Process

The enrollment process establishes a user's voice profile through multiple recordings:

```
1. User ID Entry
   ↓
2. Challenge Phase (3 recordings)
   - System generates 3 random phrases (4 words each)
   - User records each phrase
   - System validates speech matches expected phrase
   ↓
3. Passphrase Phase (3 recordings)
   - User creates custom passphrase
   - User records passphrase 3 times
   - System validates each recording matches passphrase
   ↓
4. Profile Creation
   - Store all recordings as reference samples
   - Save passphrase to database
   - Create user profile
```

**Key Steps:**
- **Challenge Recording**: 3 randomized phrases to capture voice characteristics
- **Passphrase Recording**: 3 repetitions of user-chosen passphrase
- **Validation**: Real-time transcription and similarity checking
- **Storage**: Recordings saved in `user_recordings/{user_id}/`

### Verification Process

Authentication uses multi-stage verification:

```
1. User ID Entry
   ↓
2. Passphrase Retrieval
   - Load user's passphrase from database
   ↓
3. Recording
   - User records their passphrase
   ↓
4. Verification Pipeline
   ├─ Speech-to-Text (Whisper ASR)
   ├─ Phrase Match Scoring
   ├─ Speaker Verification (ECAPA-TDNN)
   └─ Multi-reference Comparison
   ↓
5. Authentication Decision
   - Phrase match threshold: 95%
   - Speaker score threshold: 0.6
   - Prediction score threshold: 0.5
```

---

## Implementation Details

### Voice Processing Pipeline

#### Audio Conversion (`to_wav()`)
```python
Input: WebM audio from browser
↓
FFmpeg conversion: 16kHz, mono, PCM s16le
↓
Output: WAV file for model processing
```

#### Speech Recognition (`transcribe()`)
```python
Model: Whisper base
Input: WAV audio file
Process: Automatic Speech Recognition
Output: Text transcription
```

#### Speaker Verification (`compute_speaker_score()`)
```python
Model: SpeechBrain ECAPA-TDNN
Input: Two WAV files (reference vs. test)
Process: Embedding comparison
Output: Similarity score + prediction
```

### Text Similarity Matching

**Normalization**: 
- Convert to lowercase
- Remove special characters
- Keep only alphanumeric and spaces

**Similarity Calculation**:
- Uses Python's `SequenceMatcher` (Gestalt pattern matching)
- Returns ratio between 0.0 and 1.0

```python
similarity("open sesame", "open seasame") → 0.85
```

### Storage Structure

```
user_recordings/
├── user_id_1/
│   ├── challenge_0.wav      # Challenge recording 1
│   ├── challenge_1.wav      # Challenge recording 2
│   ├── challenge_2.wav      # Challenge recording 3
│   ├── passphrase_ref_0.wav # Passphrase recording 1
│   ├── passphrase_ref_1.wav # Passphrase recording 2
│   └── passphrase_ref_3.wav # Passphrase recording 3
└── user_id_2/
    └── ...
```

---

## Metrics and Thresholds

### Enrollment Metrics

| Metric | Threshold | Purpose |
|--------|-----------|---------|
| **Challenge Match Score** | ≥0.60 | Validates user spoke correct random phrase |
| **Passphrase Match Score** | ≥0.50 | Validates passphrase recording accuracy |

### Verification Metrics

| Metric | Threshold | Purpose |
|--------|-----------|---------|
| **Phrase Match Score** | ≥0.95 | Ensures correct passphrase content |
| **Average Speaker Score** | >0.6 | Voice biometric similarity |
| **Average Prediction Score** | >0.5 | Model confidence in speaker match |

### Decision Logic

```python
authenticated = (
    phrase_match_score >= 0.95 AND
    avg_speaker_score > 0.6 AND
    avg_prediction_score > 0.5
)
```

### Scoring Details

**Speaker Score**: 
- Cosine similarity between voice embeddings
- Range: -1.0 to 1.0 (higher = more similar)
- Averaged across all reference recordings

**Prediction Score**:
- Binary classification confidence
- Range: 0.0 to 1.0 (higher = more confident match)
- Averaged across all comparisons

**Phrase Match Score**:
- Sequence similarity between transcribed and expected text
- Range: 0.0 to 1.0 (1.0 = perfect match)

---

## API Endpoints

### Health Check
```
GET /health
Returns: {"status": "ok", "device": "cpu|cuda"}
```

### Enrollment

#### Start Enrollment
```
POST /enroll/start
Body: user_id
Returns: {
    enrollment_required: bool,
    challenge_id: str,
    prompts: [str, str, str]
}
```

#### Check Challenge Recording
```
POST /enroll/check-challenge
Body: prompt, file (audio)
Returns: {
    matched: bool,
    recognized: str,
    expected: str,
    score: float,
    threshold: float
}
```

#### Complete Enrollment
```
POST /enroll/complete
Body: 
    user_id, challenge_id, passphrase,
    challenge_files[] (3 audio files),
    passphrase_files[] (3 audio files)
Returns: {
    status: "enrolled",
    user_id: str,
    passphrase: str,
    passphrase_references_stored: int
}
```

### Verification

#### Get User Passphrase
```
GET /passphrase/{user_id}
Returns: {passphrase: str}
```

#### Verify User
```
POST /verify
Body: user_id, chosen_phrase, file (audio)
Returns: {
    authenticated: bool,
    phrase_matched: bool,
    phrase_match_score: float,
    speaker_authentication: {
        avg_speaker_score: float,
        avg_prediction_score: float,
        speaker_threshold: float,
        prediction_threshold: float,
        comparison_details: [...]
    },
    transcribed: str,
    reason: str
}
```

---

## Setup and Usage

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (optional, for acceleration)
- FFmpeg (for audio conversion)

### Installation

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Install FFmpeg** (if not already installed):
```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg
```

### Running the System

1. **Start the backend server**:
```bash
python speech_brain.py
```
The API will be available at `http://localhost:8000`

2. **Configure the frontend**:
Edit `index.html` line ~428:
```javascript
const API_BASE = 'http://YOUR_SERVER_IP:8000';
```

3. **Serve the frontend**:
```bash
# Simple HTTP server
python3 -m http.server 8080

# Or use any web server
```

4. **Access the application**:
Open `http://localhost:8080/index.html` in your browser

**Note**: Must use HTTPS or localhost for microphone access in browsers.

### Usage Guide

#### Enrolling a New User

1. Navigate to the **Enroll** tab
2. Enter a unique User ID
3. Click **Start Enrollment**
4. **Challenge Phase**:
   - Read 3 randomly generated phrases aloud
   - Click "Record" for each phrase
   - System validates each recording in real-time
5. **Passphrase Phase**:
   - Type your custom passphrase (3-5 words recommended)
   - Record your passphrase 3 times
   - Each recording is validated
6. Click **Complete Enrollment**
7. Success! User profile created

#### Verifying a User

1. Navigate to the **Verify** tab
2. Enter your User ID
3. Click **Load My Passphrase**
4. Record yourself saying the displayed passphrase
5. Click **Submit & Verify**
6. View authentication result with detailed metrics

---

## Key Features

✅ **Multi-Factor Authentication**: Combines voice biometrics + passphrase content  
✅ **Anti-Spoofing**: Multiple reference recordings prevent replay attacks  
✅ **Real-time Feedback**: Instant validation during enrollment  
✅ **Detailed Metrics**: Comprehensive scoring for transparency  
✅ **User-Friendly UI**: Modern, responsive web interface  
✅ **Flexible Deployment**: CPU or GPU acceleration support  
✅ **Secure Storage**: Isolated recording storage per user

---

## Technical Stack

| Component | Technology |
|-----------|-----------|
| Backend Framework | FastAPI |
| Speaker Recognition | SpeechBrain ECAPA-TDNN |
| Speech-to-Text | OpenAI Whisper |
| Audio Processing | FFmpeg, PyDub |
| Database | SQLite |
| Frontend | HTML5, JavaScript (Web Audio API) |
| Deep Learning | PyTorch |

---

## Security Considerations

- **Voice Recordings**: Stored locally, ensure proper file system permissions
- **Database**: SQLite stores passphrases in plaintext (consider encryption for production)
- **Network**: Use HTTPS in production environments
- **CORS**: Currently allows all origins (`*`), restrict in production
- **Session Management**: In-memory enrollment sessions expire naturally

---

## Performance Notes

**Model Loading Time**: 
- First startup: ~30-60 seconds (downloads pre-trained models)
- Subsequent starts: <10 seconds (uses cached models)

**Inference Time** (per verification):
- CPU: 2-5 seconds
- CUDA GPU: <1 second

**Storage Requirements**:
- Per user: ~1-2 MB (6 WAV files @ 16kHz)
- Models: ~1.5 GB (SpeechBrain + Whisper cached models)

---

## Troubleshooting

**Microphone Not Working**:
- Ensure HTTPS or localhost access
- Check browser permissions
- Verify FFmpeg installation

**Poor Recognition Accuracy**:
- Speak clearly and at normal volume
- Use a quiet environment
- Ensure microphone quality is adequate

**Low Verification Scores**:
- Adjust thresholds in `speech_brain.py` lines 312-313
- Ensure consistent recording conditions
- Re-enroll if voice characteristics change significantly

---

## File Descriptions

- **`speech_brain.py`**: Main backend implementation with advanced metrics
- **`app.py`**: Simplified backend alternative (1 passphrase recording)
- **`index.html`**: Complete web interface with enrollment/verification
- **`requirements.txt`**: All Python dependencies with specific versions
- **`voice_auth.db`**: SQLite database (auto-created)
- **`user_recordings/`**: Voice sample storage (auto-created)
- **`pretrained_models/`**: Cached ML models (auto-downloaded)

---

## License and Credits

**Models Used**:
- SpeechBrain ECAPA-TDNN: [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
- OpenAI Whisper: [openai/whisper](https://github.com/openai/whisper)

**Frameworks**:
- [SpeechBrain](https://speechbrain.github.io/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [PyTorch](https://pytorch.org/)

---

## Future Enhancements

- [ ] Speech enhancement for noisy environments
- [ ] Multi-language support
- [ ] Liveness detection (anti-recording playback)
- [ ] Web-based enrollment without local storage
- [ ] OAuth integration
- [ ] Admin dashboard for user management

---

**Last Updated**: March 2026  
**Version**: 1.0
