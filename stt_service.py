"""
Speech-to-Text Service using Whisper (faster-whisper)

Uses the 'base' model on CPU for local speech recognition.
Singleton instance is created at import time for reuse across requests.
"""
import os
from faster_whisper import WhisperModel

# Model selection: 'base' is fast, 'small' or 'medium' are higher quality
MODEL_SIZE = "base"

class STTService:
    def __init__(self):
        # Run on CPU for maximum compatibility (use device="cuda" for NVIDIA GPU)
        print(f"Loading Whisper model ({MODEL_SIZE})...")
        self.model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
        print("Whisper model ready.")

    def transcribe(self, audio_path: str) -> str:
        """Transcribe an audio file to text.
        
        Args:
            audio_path: Path to the audio file (WAV, MP3, etc.)
        
        Returns:
            Transcribed text string, or error message if file not found.
        """
        if not os.path.exists(audio_path):
            return "Audio file not found."

        segments, info = self.model.transcribe(audio_path, beam_size=5)
        
        # Concatenate all segments into a single string
        full_text = " ".join([segment.text for segment in segments])
        return full_text.strip()

# Singleton instance
stt_service = STTService()
