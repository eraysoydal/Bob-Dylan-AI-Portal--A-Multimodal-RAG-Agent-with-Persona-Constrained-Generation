"""
Bob Dylan AI Portal — FastAPI Backend

Main HTTP server handling:
  - /chat: Text chat via LangGraph agent → voice generation → Unreal Engine lip sync
  - /voice-chat: Audio upload → Whisper STT → LangGraph agent → voice generation
  - Static file serving for the Artroom frontend and generated audio

Dependencies: LM Studio (remote), XTTS v2 (local), Unreal Engine bridge (remote)
"""
import os
import shutil
import uuid
import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from agent import graph
from stt_service import stt_service

app = FastAPI(title="Bob Dylan AI Backend")

# Directory setup
TEMP_DIR = "temp_audio"
GENERATED_DIR = "generated_audio"
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(GENERATED_DIR, exist_ok=True)

# Serve the Artroom frontend and generated audio files as static assets
app.mount("/artroom", StaticFiles(directory="Bob-Dylan-artroom"), name="artroom")
app.mount("/audio", StaticFiles(directory=GENERATED_DIR), name="audio")

# CORS middleware for frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

async def generate_dylan_voice(text: str):
    """Generate speech in Dylan's cloned voice using the XTTS v2 server.
    
    Strips expression tags (e.g. [EXPRESSION: THOUGHTFUL]) before sending
    to the TTS server, since they are metadata not spoken text.
    
    Returns:
        Audio URL path (e.g. /audio/uuid.wav) or None on failure.
    """
    try:
        import re
        clean_text = re.sub(r"\[EXPRESSION:.*?\]", "", text).strip()
        if not clean_text:
            return None

        async with httpx.AsyncClient() as client:
            # XTTS server runs on the same machine (localhost:8001)
            response = await client.post(
                "http://localhost:8001/generate",
                json={"text": clean_text, "speaker_wav": "bobdylan.wav"},
                timeout=120.0
            )
            if response.status_code == 200:
                audio_url = response.json().get("audio_url")
                print(f"-> Voice generated successfully: {audio_url}")
                return audio_url
            else:
                print(f"-> XTTS Error: Server returned {response.status_code}")
    except Exception as e:
        print(f"-> Could not connect to XTTS server: {e}")
    return None

UE_BRIDGE_URL = "http://100.69.114.80:8500"

async def send_audio_to_unreal(audio_url: str, text: str):
    """Send the generated WAV file to the Unreal Engine machine for lip sync.
    
    The UE bridge (ue_bridge.py) runs on the Windows GPU PC and receives
    the audio file via HTTP POST, then triggers playback on the MetaHuman.
    """
    try:
        wav_path = os.path.join(GENERATED_DIR, audio_url.split("/")[-1])
        if not os.path.exists(wav_path):
            print(f"-> WAV not found: {wav_path}")
            return
        
        async with httpx.AsyncClient(timeout=30) as client:
            with open(wav_path, "rb") as f:
                files = {"audio": (os.path.basename(wav_path), f, "audio/wav")}
                data = {"text": text}
                resp = await client.post(f"{UE_BRIDGE_URL}/speak", files=files, data=data)
                if resp.status_code == 200:
                    print(f"-> WAV sent to UE successfully!")
                else:
                    print(f"-> UE bridge error: {resp.status_code}")
    except Exception as e:
        print(f"-> UE bridge connection failed: {e}")

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """Handle text chat: user message → LangGraph agent → voice → UE lip sync."""
    try:
        config = {"recursion_limit": 10}
        inputs = {"messages": [HumanMessage(content=request.message)]}
        
        # Stream through the LangGraph agent and collect the final AI response
        final_message = ""
        for event in graph.stream(inputs, config):
            for node, value in event.items():
                if "messages" in value:
                    for msg in value["messages"]:
                        if msg.type == "ai" and not msg.tool_calls:
                            final_message = msg.content
        
        # Generate voice (Dylan speaks in the background)
        audio_url = await generate_dylan_voice(final_message)
        
        # Send WAV to Unreal Engine for MetaHuman lip sync
        if audio_url:
            await send_audio_to_unreal(audio_url, final_message)
        
        return {
            "response": final_message, 
            "audio_url": audio_url,
            "status": "success"
        }
    except Exception as e:
        import traceback
        print("\n!!! BACKEND ERROR !!!")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/voice-chat")
async def voice_chat_endpoint(file: UploadFile = File(...)):
    """Handle voice chat: audio upload → Whisper STT → LangGraph agent → voice."""
    file_id = str(uuid.uuid4())
    temp_file_path = os.path.join(TEMP_DIR, f"{file_id}_{file.filename}")
    
    try:
        # Save uploaded audio to temp directory
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Transcribe audio to text using Whisper
        transcribed_text = stt_service.transcribe(temp_file_path)
        if not transcribed_text:
            return {"response": "Anlayamadım dostum...", "status": "error"}

        # Process through the LangGraph agent
        inputs = {"messages": [HumanMessage(content=transcribed_text)]}
        final_message = ""
        for event in graph.stream(inputs, {"recursion_limit": 10}):
            for node, value in event.items():
                if "messages" in value:
                    for msg in value["messages"]:
                        if msg.type == "ai" and not msg.tool_calls:
                            final_message = msg.content

        # Generate voice response
        audio_url = await generate_dylan_voice(final_message)

        return {
            "transcription": transcribed_text,
            "response": final_message,
            "audio_url": audio_url,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up temp audio file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@app.get("/")
async def root():
    return {"message": "Bob Dylan AI Backend is running. The wind is blowin'..."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
