"""
audio_postprocess.py — Broadcast-Quality Audio Finisher
Applies compression · noise gate · EQ · normalisation · optional music mix
"""

import os
import logging
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ─── Post-Process Configuration ───────────────────────────────────────────────

@dataclass
class PostProcessConfig:
    # Normalisation target (dBFS) — broadcast standard is -3
    target_dbfs: float = -3.0

    # Noise gate: strip silence below this threshold (dBFS)
    noise_gate_threshold: float = -40.0

    # Compression: reduce dynamic range
    compression_threshold: float = -18.0   # dBFS
    compression_ratio: float = 3.0         # 3:1 compression
    compression_attack_ms: float = 5.0
    compression_release_ms: float = 50.0

    # EQ: subtle bass warmth for authoritative voice
    low_shelf_gain_db: float = 2.0         # boost below 200 Hz
    high_shelf_gain_db: float = 1.5        # air above 8 kHz

    # Optional background music
    add_bg_music: bool = False
    bg_music_path: str = ""
    bg_music_volume_db: float = -20.0      # -20 dB under voice = ~10% level
    bg_fade_in_ms: int = 500
    bg_fade_out_ms: int = 800

    # Intro sting
    add_intro_sting: bool = False
    intro_sting_path: str = ""
    intro_sting_duration_ms: int = 2000

    # Output
    output_sample_rate: int = 22050
    output_bit_depth: int = 16


# ─── Core Processor ───────────────────────────────────────────────────────────

class AudioPostProcessor:
    """
    Requires: pip install pydub numpy
    Optional: pip install noisereduce (for advanced noise reduction)
    """

    def __init__(self, config: PostProcessConfig = None):
        self.config = config or PostProcessConfig()
        try:
            from pydub import AudioSegment, effects
            self._AudioSegment = AudioSegment
            self._effects = effects
        except ImportError:
            raise RuntimeError("pydub not installed. Run: pip install pydub")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _load(self, path: str):
        ext = Path(path).suffix.lstrip(".")
        return self._AudioSegment.from_file(path, format=ext)

    def _normalise(self, audio):
        """Normalise peak to target_dbfs."""
        return self._effects.normalize(audio) + (self.config.target_dbfs - 0.0)
        # normalize() peaks at 0 dBFS, then we offset to target

    def _noise_gate(self, audio):
        """Strip segments below noise floor threshold."""
        threshold = self.config.noise_gate_threshold
        chunks = self._effects.split_on_silence(
            audio,
            min_silence_len=100,
            silence_thresh=threshold,
            keep_silence=80,     # ms — keep short breath gaps
        )
        if not chunks:
            return audio
        result = chunks[0]
        for chunk in chunks[1:]:
            result += chunk
        return result

    def _compress(self, audio):
        """Simple gain-based compression (pydub doesn't have native compressor)."""
        import numpy as np
        samples = audio.get_array_of_samples()
        arr = np.array(samples, dtype=np.float32)

        threshold_linear = 10 ** (self.config.compression_threshold / 20)
        ratio = self.config.compression_ratio

        # Simple hard-knee compressor
        magnitude = np.abs(arr) / 32768.0
        gain = np.where(
            magnitude > threshold_linear,
            (threshold_linear + (magnitude - threshold_linear) / ratio) / (magnitude + 1e-9),
            1.0
        )
        compressed = arr * gain
        compressed = np.clip(compressed, -32768, 32767).astype(np.int16)

        return audio._spawn(compressed.tobytes())

    def _eq_voice(self, audio):
        """
        Subtle EQ to warm up voice and add air.
        Uses pydub's low_pass_filter / high_pass_filter as approximation.
        For true parametric EQ, use scipy or librosa.
        """
        try:
            from scipy.signal import butter, sosfilt
            import numpy as np

            samples = audio.get_array_of_samples()
            arr = np.array(samples, dtype=np.float32)
            sr = audio.frame_rate

            # Low shelf boost (< 200 Hz) — +2 dB
            sos_low = butter(2, 200 / (sr / 2), btype="low", output="sos")
            low_band = sosfilt(sos_low, arr)
            arr += low_band * (10 ** (self.config.low_shelf_gain_db / 20) - 1)

            # High shelf boost (> 8 kHz) — +1.5 dB
            if sr / 2 > 8000:
                sos_high = butter(2, 8000 / (sr / 2), btype="high", output="sos")
                high_band = sosfilt(sos_high, arr)
                arr += high_band * (10 ** (self.config.high_shelf_gain_db / 20) - 1)

            arr = np.clip(arr, -32768, 32767).astype(np.int16)
            return audio._spawn(arr.tobytes())

        except ImportError:
            logger.warning("scipy not available — skipping EQ. Run: pip install scipy")
            return audio

    def _add_background_music(self, voice_audio):
        """Overlay subtle background music under the voice."""
        if not self.config.bg_music_path or not os.path.exists(self.config.bg_music_path):
            logger.warning("Background music path not found — skipping.")
            return voice_audio

        bg = self._load(self.config.bg_music_path)

        # Loop music if shorter than voice
        while len(bg) < len(voice_audio):
            bg = bg + bg

        bg = bg[: len(voice_audio)]
        bg = bg + self.config.bg_music_volume_db    # duck the volume
        bg = bg.fade_in(self.config.bg_fade_in_ms).fade_out(self.config.bg_fade_out_ms)

        return voice_audio.overlay(bg)

    def _add_intro_sting(self, voice_audio):
        """Prepend a short intro sting before the voice."""
        if not self.config.intro_sting_path or not os.path.exists(self.config.intro_sting_path):
            logger.warning("Intro sting path not found — skipping.")
            return voice_audio

        sting = self._load(self.config.intro_sting_path)
        sting = sting[: self.config.intro_sting_duration_ms]
        return sting + voice_audio

    def _resample(self, audio):
        """Set output sample rate and bit depth."""
        return (
            audio
            .set_frame_rate(self.config.output_sample_rate)
            .set_sample_width(self.config.output_bit_depth // 8)
            .set_channels(1)
        )

    # ── Main Pipeline ─────────────────────────────────────────────────────────

    def process(self, input_path: str, output_path: str) -> dict:
        """
        Full post-processing pipeline.

        Args:
            input_path:  Raw TTS WAV file.
            output_path: Processed broadcast-ready WAV.

        Returns:
            dict with before/after loudness stats.
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        audio = self._load(input_path)
        before_dbfs = audio.dBFS
        before_peak = audio.max_dBFS

        logger.info(f"[POST] Loaded: {input_path} | dBFS={before_dbfs:.1f} | peak={before_peak:.1f}")

        # Pipeline
        audio = self._noise_gate(audio)
        audio = self._compress(audio)
        audio = self._eq_voice(audio)
        audio = self._normalise(audio)

        # Optional layers
        if self.config.add_intro_sting:
            audio = self._add_intro_sting(audio)
        if self.config.add_bg_music:
            audio = self._add_background_music(audio)

        # Final resample + export
        audio = self._resample(audio)
        audio.export(output_path, format="wav")

        after_dbfs = audio.dBFS
        stats = {
            "input": input_path,
            "output": output_path,
            "before_dbfs": round(before_dbfs, 2),
            "after_dbfs": round(after_dbfs, 2),
            "duration_ms": len(audio),
            "sample_rate": self.config.output_sample_rate,
        }
        logger.info(f"[POST] Done → {output_path} | dBFS={after_dbfs:.1f} | {len(audio)}ms")
        return stats


# ─── CLI Test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else "output/test_voice.wav"
    dst = sys.argv[2] if len(sys.argv) > 2 else "output/final_voice.wav"

    processor = AudioPostProcessor()
    stats = processor.process(src, dst)
    print("Post-processing stats:", stats)
