"""
voice_pipeline.py — Full Chelulu Voice Pipeline Orchestrator
Ties together: Preprocess → TTS → Post-Process → Play
Supports real-time queue, async execution, and latency benchmarking.
"""

import os
import sys
import time
import queue
import asyncio
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime

# ── Local modules ──
from preprocess import preprocess
from tts_engine import VoiceConfig, get_engine
from audio_postprocess import AudioPostProcessor, PostProcessConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("voice_pipeline")


# ─── Pipeline Configuration ───────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    engine: str = "gtts"                    # "elevenlabs" | "coqui" | "gtts"
    output_dir: str = "output"
    enable_postprocessing: bool = True
    enable_playback: bool = False           # Set True if audio device available
    max_queue_size: int = 10
    latency_target_seconds: float = 2.0    # SLA threshold for alerts
    ssml: bool = False                     # Use SSML preprocessing


# ─── Latency Benchmark ────────────────────────────────────────────────────────

@dataclass
class LatencyReport:
    event: str
    raw_text: str
    clean_text: str
    preprocess_ms: float
    tts_ms: float
    postprocess_ms: float
    total_ms: float
    meets_sla: bool
    output_file: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def summary(self) -> str:
        sla = "✅" if self.meets_sla else "⚠️ MISSED SLA"
        return (
            f"\n{'─'*60}\n"
            f"  Event       : {self.event}\n"
            f"  Preprocess  : {self.preprocess_ms:.1f} ms\n"
            f"  TTS         : {self.tts_ms:.1f} ms\n"
            f"  Post-process: {self.postprocess_ms:.1f} ms\n"
            f"  TOTAL       : {self.total_ms:.1f} ms  {sla}\n"
            f"  Output      : {self.output_file}\n"
            f"{'─'*60}"
        )


# ─── Main Pipeline ────────────────────────────────────────────────────────────

class VoicePipeline:
    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig()
        self.voice_cfg = VoiceConfig(engine=self.config.engine)
        self.engine = get_engine(self.voice_cfg)
        self.postprocessor = AudioPostProcessor(PostProcessConfig()) if config.enable_postprocessing else None
        self._queue: queue.Queue = queue.Queue(maxsize=self.config.max_queue_size)
        self._worker_thread: threading.Thread | None = None
        self._running = False
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)

    # ── Single Shot ───────────────────────────────────────────────────────────

    def speak(self, raw_text: str, event_name: str = "update") -> LatencyReport:
        """
        Full pipeline: raw text → WAV file (+ optional playback).
        Returns a LatencyReport with per-stage latencies.
        """
        ts = datetime.now().strftime("%H%M%S_%f")[:10]
        raw_path = os.path.join(self.config.output_dir, f"raw_{ts}.wav")
        final_path = os.path.join(self.config.output_dir, f"final_{ts}.wav")

        # 1. Preprocess
        t0 = time.perf_counter()
        clean_text = preprocess(raw_text, ssml=self.config.ssml)
        preprocess_ms = (time.perf_counter() - t0) * 1000

        # 2. TTS
        t1 = time.perf_counter()
        self.engine.synthesize(clean_text, raw_path)
        tts_ms = (time.perf_counter() - t1) * 1000

        # 3. Post-process
        t2 = time.perf_counter()
        if self.postprocessor:
            self.postprocessor.process(raw_path, final_path)
            os.unlink(raw_path)     # clean up raw
        else:
            os.rename(raw_path, final_path)
        postprocess_ms = (time.perf_counter() - t2) * 1000

        total_ms = preprocess_ms + tts_ms + postprocess_ms

        # 4. Optional playback
        if self.config.enable_playback:
            self._play(final_path)

        report = LatencyReport(
            event=event_name,
            raw_text=raw_text,
            clean_text=clean_text,
            preprocess_ms=round(preprocess_ms, 2),
            tts_ms=round(tts_ms, 2),
            postprocess_ms=round(postprocess_ms, 2),
            total_ms=round(total_ms, 2),
            meets_sla=total_ms <= (self.config.latency_target_seconds * 1000),
            output_file=final_path,
        )
        logger.info(report.summary())
        return report

    # ── Real-Time Queue ───────────────────────────────────────────────────────

    def start_queue(self):
        """Start background worker thread for queued announcements."""
        self._running = True
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()
        logger.info("Voice queue started.")

    def enqueue(self, text: str, event_name: str = "event"):
        """Add an announcement to the real-time queue (non-blocking)."""
        try:
            self._queue.put_nowait((text, event_name))
            logger.info(f"Queued: [{event_name}] {text[:60]}")
        except queue.Full:
            logger.warning("Queue full — dropping announcement.")

    def stop_queue(self):
        self._running = False
        self._queue.join()
        logger.info("Voice queue stopped.")

    def _worker(self):
        while self._running:
            try:
                text, event = self._queue.get(timeout=0.5)
                self.speak(text, event)
                self._queue.task_done()
            except queue.Empty:
                continue

    # ── Playback ──────────────────────────────────────────────────────────────

    def _play(self, path: str):
        try:
            import simpleaudio as sa
            import wave
            with wave.open(path, "rb") as wf:
                audio_data = wf.readframes(wf.getnframes())
                num_channels = wf.getnchannels()
                bytes_per_sample = wf.getsampwidth()
                sample_rate = wf.getframerate()
            play_obj = sa.play_buffer(audio_data, num_channels, bytes_per_sample, sample_rate)
            play_obj.wait_done()
        except ImportError:
            logger.warning("simpleaudio not installed — skipping playback. Run: pip install simpleaudio")
        except Exception as e:
            logger.error(f"Playback error: {e}")


# ─── Test Suite ───────────────────────────────────────────────────────────────

TEST_SCENARIOS = {
    "small_move": [
        "Nifty50 up 0.5% at 22,150.",
        "Infosys trading flat at ₹1,450. Volume normal.",
    ],
    "big_spike": [
        "HDFC Bank surges 5.2%, biggest single-day gain in Q3.",
        "Sensex rallies 1,200 pts as RBI holds rates steady.",
    ],
    "market_crash": [
        "Nifty50 crashes 4.8%, triggering circuit breaker. All sectors in red.",
        "FII net selling ₹8,500 Cr. Rupee at 84.5 against dollar.",
    ],
}

CHECKLIST = [
    "Does tone remain controlled across all scenarios?",
    "Are pauses natural between data points?",
    "Does it sound robotic or human?",
    "Is latency under 2 seconds (SLA)?",
    "Is audio clean with no clipping?",
]


def run_tests(engine: str = "gtts"):
    """Run the full 3-scenario test suite and print a benchmark report."""
    print("\n" + "=" * 60)
    print("  CHELULU VOICE PIPELINE — BENCHMARK TEST SUITE")
    print("=" * 60)

    cfg = PipelineConfig(engine=engine, enable_postprocessing=True, enable_playback=False)
    pipeline = VoicePipeline(cfg)
    reports: list[LatencyReport] = []

    for scenario, scripts in TEST_SCENARIOS.items():
        print(f"\n▶ Scenario: {scenario.upper()}")
        for script in scripts:
            report = pipeline.speak(script, event_name=scenario)
            reports.append(report)

    # ── Summary Table ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  LATENCY BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"{'Event':<15} {'Pre(ms)':<10} {'TTS(ms)':<10} {'Post(ms)':<12} {'Total(ms)':<12} {'SLA'}")
    print("-" * 60)
    for r in reports:
        sla = "✅" if r.meets_sla else "❌"
        print(f"{r.event:<15} {r.preprocess_ms:<10.1f} {r.tts_ms:<10.1f} {r.postprocess_ms:<12.1f} {r.total_ms:<12.1f} {sla}")

    avg_total = sum(r.total_ms for r in reports) / len(reports)
    sla_pass = sum(1 for r in reports if r.meets_sla)
    print(f"\n  Average latency : {avg_total:.1f} ms")
    print(f"  SLA pass rate   : {sla_pass}/{len(reports)}")

    # ── Quality Checklist ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  QUALITY CHECKLIST (Manual Review Required)")
    print("=" * 60)
    for item in CHECKLIST:
        print(f"  ☐  {item}")

    print("\n  Generated files are in ./output/")
    print("  Play them with: python -m simpleaudio output/final_*.wav")


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    engine = sys.argv[1] if len(sys.argv) > 1 else "gtts"
    run_tests(engine=engine)
