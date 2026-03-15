"""
tts_engine.py — Dual TTS Engine (ElevenLabs Premium  |  Coqui Free/Offline)
Chelulu Voice Profile: Calm · Authoritative · Neutral · Clear
"""

import os
import time
import asyncio
import logging
from pathlib import Path
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ─── Voice Configuration ──────────────────────────────────────────────────────

@dataclass
class VoiceConfig:
    """
    Central voice parameter store — the 'Chelulu style'.
    Edit this to tune personality across the entire pipeline.
    """
    # Prosody
    speed: float = 0.95          # Slightly slower than default (1.0)
    pitch_shift_st: int = -2     # Semitones below default — authoritative bass
    stability: float = 0.82      # ElevenLabs: 0–1, higher = more consistent
    similarity_boost: float = 0.75  # ElevenLabs: voice adherence
    style: float = 0.10          # ElevenLabs: slight expressiveness (keep low)
    use_speaker_boost: bool = True

    # Output format
    sample_rate: int = 22050     # Hz — compatible with SadTalker / VTube
    bit_depth: int = 16          # PCM 16-bit
    output_format: str = "wav"

    # Engine selection: "elevenlabs" | "coqui" | "gtts" (fallback)
    engine: str = "elevenlabs"

    # ElevenLabs specific
    elevenlabs_api_key: str = field(
        default_factory=lambda: os.getenv("ELEVENLABS_API_KEY", "")
    )
    elevenlabs_voice_id: str = "EXAVITQu4vr4xnSDxMaL"  # "Bella" — calm female
    # Other good IDs:
    #   "VR6AewLTigWG4xSOukaG" → Arnold  (deep male)
    #   "pNInz6obpgDQGcFmaJgB" → Adam    (neutral male)
    #   "ThT5KcBeYPX3keUQqHPh" → Dorothy (clear female)

    # Coqui specific
    coqui_model: str = "tts_models/en/ljspeech/tacotron2-DDC"
    coqui_vocoder: str = "vocoder_models/en/ljspeech/hifigan_v2"


# ─── Abstract Base ────────────────────────────────────────────────────────────

class TTSEngine(ABC):
    def __init__(self, config: VoiceConfig):
        self.config = config

    @abstractmethod
    def synthesize(self, text: str, output_path: str) -> float:
        """
        Synthesize text to WAV file.
        Returns: latency in seconds.
        """

    @abstractmethod
    def synthesize_stream(self, text: str):
        """Yield audio chunks for real-time streaming."""


# ─── ElevenLabs Engine ────────────────────────────────────────────────────────

class ElevenLabsEngine(TTSEngine):
    """
    Premium cloud TTS via ElevenLabs API.
    Requires: pip install elevenlabs
    """

    def __init__(self, config: VoiceConfig):
        super().__init__(config)
        try:
            from elevenlabs.client import ElevenLabs
            from elevenlabs import VoiceSettings
            self._client = ElevenLabs(api_key=config.elevenlabs_api_key)
            self._VoiceSettings = VoiceSettings
            logger.info("ElevenLabs engine initialised.")
        except ImportError:
            raise RuntimeError(
                "ElevenLabs SDK not installed. Run: pip install elevenlabs"
            )

    def synthesize(self, text: str, output_path: str) -> float:
        t0 = time.perf_counter()
        audio = self._client.text_to_speech.convert(
            voice_id=self.config.elevenlabs_voice_id,
            text=text,
            model_id="eleven_multilingual_v2",
            voice_settings=self._VoiceSettings(
                stability=self.config.stability,
                similarity_boost=self.config.similarity_boost,
                style=self.config.style,
                use_speaker_boost=self.config.use_speaker_boost,
            ),
            output_format="pcm_22050",   # raw PCM → we wrap to WAV below
        )
        latency = time.perf_counter() - t0

        # Write WAV
        import wave, struct
        pcm_bytes = b"".join(audio)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with wave.open(output_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)          # 16-bit
            wf.setframerate(self.config.sample_rate)
            wf.writeframes(pcm_bytes)

        logger.info(f"[ElevenLabs] Synthesized in {latency:.2f}s → {output_path}")
        return latency

    def synthesize_stream(self, text: str):
        audio_stream = self._client.text_to_speech.convert_as_stream(
            voice_id=self.config.elevenlabs_voice_id,
            text=text,
            model_id="eleven_multilingual_v2",
            voice_settings=self._VoiceSettings(
                stability=self.config.stability,
                similarity_boost=self.config.similarity_boost,
            ),
        )
        for chunk in audio_stream:
            yield chunk


# ─── Coqui TTS Engine ─────────────────────────────────────────────────────────

class CoquiEngine(TTSEngine):
    """
    Free offline TTS via Coqui TTS.
    Requires: pip install TTS
    """

    def __init__(self, config: VoiceConfig):
        super().__init__(config)
        try:
            from TTS.api import TTS
            self._tts = TTS(
                model_name=config.coqui_model,
                vocoder_name=config.coqui_vocoder,
                progress_bar=False,
                gpu=False,
            )
            logger.info("Coqui TTS engine initialised.")
        except ImportError:
            raise RuntimeError(
                "Coqui TTS not installed. Run: pip install TTS"
            )

    def synthesize(self, text: str, output_path: str) -> float:
        t0 = time.perf_counter()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        self._tts.tts_to_file(
            text=text,
            file_path=output_path,
            speed=self.config.speed,
        )
        latency = time.perf_counter() - t0
        logger.info(f"[Coqui] Synthesized in {latency:.2f}s → {output_path}")
        return latency

    def synthesize_stream(self, text: str):
        """Coqui doesn't natively stream — synthesize to buffer and yield."""
        import io, wave
        wav_io = io.BytesIO()
        self._tts.tts_to_file(text=text, file_path=wav_io, speed=self.config.speed)
        wav_io.seek(0)
        chunk_size = 4096
        while True:
            chunk = wav_io.read(chunk_size)
            if not chunk:
                break
            yield chunk


# ─── gTTS Fallback ────────────────────────────────────────────────────────────

class GTTSEngine(TTSEngine):
    """
    Zero-dependency fallback using Google Text-to-Speech (requires internet).
    Requires: pip install gtts pydub
    """

    def __init__(self, config: VoiceConfig):
        super().__init__(config)
        try:
            from gtts import gTTS
            self._gTTS = gTTS
            logger.info("gTTS fallback engine initialised.")
        except ImportError:
            raise RuntimeError("gTTS not installed. Run: pip install gtts")

    def synthesize(self, text: str, output_path: str) -> float:
        from pydub import AudioSegment
        import tempfile

        t0 = time.perf_counter()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        tts = self._gTTS(text=text, lang="en-IN", slow=False)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tts.save(tmp.name)
            mp3_path = tmp.name

        # Convert MP3 → WAV at target sample rate
        audio = (
            AudioSegment.from_mp3(mp3_path)
            .set_frame_rate(self.config.sample_rate)
            .set_sample_width(2)
            .set_channels(1)
        )
        audio.export(output_path, format="wav")
        os.unlink(mp3_path)

        latency = time.perf_counter() - t0
        logger.info(f"[gTTS] Synthesized in {latency:.2f}s → {output_path}")
        return latency

    def synthesize_stream(self, text: str):
        import tempfile
        tts = self._gTTS(text=text, lang="en-IN", slow=False)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tts.save(tmp.name)
            tmp_path = tmp.name
        with open(tmp_path, "rb") as f:
            while True:
                chunk = f.read(4096)
                if not chunk:
                    break
                yield chunk
        os.unlink(tmp_path)


# ─── Factory ──────────────────────────────────────────────────────────────────

def get_engine(config: VoiceConfig = None) -> TTSEngine:
    """Return the appropriate engine based on config.engine value."""
    config = config or VoiceConfig()
    engines = {
        "elevenlabs": ElevenLabsEngine,
        "coqui": CoquiEngine,
        "gtts": GTTSEngine,
    }
    cls = engines.get(config.engine)
    if not cls:
        raise ValueError(f"Unknown engine: {config.engine}. Choose from {list(engines)}")
    return cls(config)


# ─── CLI Test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from preprocess import preprocess

    engine_name = sys.argv[1] if len(sys.argv) > 1 else "gtts"
    cfg = VoiceConfig(engine=engine_name)
    engine = get_engine(cfg)

    raw = "Nifty50 is up 0.9% at 22,450. Reliance Industries gained 2.34% to ₹2845.50."
    clean = preprocess(raw)
    print(f"Speaking: {clean}")
    latency = engine.synthesize(clean, "output/test_voice.wav")
    print(f"Latency: {latency:.2f}s")
