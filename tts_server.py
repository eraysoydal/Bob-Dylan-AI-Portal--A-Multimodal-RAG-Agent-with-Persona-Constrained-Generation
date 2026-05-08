"""
XTTS v2 Voice Cloning Server

Clones Bob Dylan's voice using Coqui XTTS v2 model.
Speaker embedding is computed once at startup and cached for fast inference.
Runs on CPU (Apple Silicon MPS doesn't support complex numbers needed by XTTS).

Endpoint: POST /generate {"text": "...", "language": "en"}
Returns: {"audio_url": "/audio/uuid.wav", "status": "success"}
"""
import os
import torch
import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# PyTorch 2.6+ compatibility patch
original_load = torch.load
torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, "weights_only": False})

app = FastAPI()

# XTTS runs on CPU (Apple Silicon MPS doesn't support complex numbers)
device = "cpu"
print(f"TTS Device: {device}")

print("Loading XTTS v2 model...")
from TTS.api import TTS
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
print("XTTS v2 model ready.")

OUTPUT_DIR = "generated_audio"
SPEAKER_WAV = "bobdylan.wav"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Compute and Cache Speaker Embedding at Startup ─────────────────────────
# Done once at startup instead of per-request → significant speed improvement
gpt_cond_latent = None
speaker_embedding = None

def load_speaker_cache():
    """Pre-compute Dylan's voice characteristics from the reference audio."""
    global gpt_cond_latent, speaker_embedding
    if not os.path.exists(SPEAKER_WAV):
        print(f"⚠️  Reference audio not found: {SPEAKER_WAV}")
        return
    print("Analyzing Dylan's voice characteristics (one-time operation)...")
    # Use XTTS internal model to compute conditioning latents
    gpt_cond_latent, speaker_embedding = tts.synthesizer.tts_model.get_conditioning_latents(
        audio_path=[SPEAKER_WAV],
        gpt_cond_len=30,          # Use 30 seconds from reference
        max_ref_length=60,        # Maximum 60 seconds reference
    )
    print("✅ Voice characteristics cached! Subsequent requests will be much faster.")

load_speaker_cache()
# ─────────────────────────────────────────────────────────────────────────────

def detect_language(text: str) -> str:
    """Detect whether the text is Turkish or English."""
    turkish_chars = set('çğışöüÇĞİŞÖÜ')
    if any(c in turkish_chars for c in text):
        return "tr"
    turkish_words = {'bir', 've', 'bu', 'da', 'de', 'mi', 'ne', 'için', 'gibi', 'ben', 'sen', 'nasıl', 'var', 'ne', 'değil'}
    words = set(text.lower().split())
    if len(words & turkish_words) >= 2:
        return "tr"
    return "en"

class TTSRequest(BaseModel):
    text: str
    speaker_wav: str = SPEAKER_WAV
    language: str = ""

@app.post("/generate")
async def generate_voice(request: TTSRequest):
    """Generate speech using Dylan's cached voice embedding.
    
    Supports both English and Turkish via automatic language detection.
    Uses the pre-cached speaker embedding for fast inference.
    """
    global gpt_cond_latent, speaker_embedding

    if gpt_cond_latent is None or speaker_embedding is None:
        raise HTTPException(status_code=503, detail="Speaker embedding not loaded yet.")

    try:
        lang = request.language if request.language else detect_language(request.text)
        print(f"🎙️ Language: {lang} | '{request.text[:60]}...'")

        output_filename = f"{uuid.uuid4()}.wav"
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        # Generate speech using the cached embedding (no re-analysis needed)
        import torch
        with torch.no_grad():
            out = tts.synthesizer.tts_model.inference(
                text=request.text,
                language=lang,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                temperature=0.5,
                length_penalty=1.0,
                repetition_penalty=3.0,
                top_k=30,
                top_p=0.8,
                speed=1.1,
                enable_text_splitting=True,
            )

        # Write audio to WAV file
        import soundfile as sf
        import numpy as np
        audio = out["wav"]
        if isinstance(audio, torch.Tensor):
            audio = audio.cpu().numpy()
        sf.write(output_path, audio, 24000)

        return {"audio_url": f"/audio/{output_filename}", "status": "success"}

    except Exception as e:
        print(f"❌ TTS Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
