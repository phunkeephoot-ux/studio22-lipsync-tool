"""
Audio analyzer — extracts BPM, beat times, energy envelope, and key dynamics
from any audio file (mp3, wav, flac, m4a, ogg).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import librosa
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AudioAnalysis:
    """Full analysis result for one audio file."""
    file_path: str
    duration: float           # seconds
    bpm: float                # detected tempo
    bpm_confidence: float     # 0.0 – 1.0
    beat_times: np.ndarray    # time of each beat (seconds)
    downbeat_times: np.ndarray  # every 4th beat (bar starts)
    energy_envelope: np.ndarray  # RMS energy, 1 value per frame
    energy_times: np.ndarray     # time axis for energy_envelope
    dynamic_peaks: np.ndarray    # times of energy spikes (drops, hooks)
    sample_rate: int
    suggested_bpm_range: tuple[int, int] = field(default_factory=lambda: (0, 0))

    # ---------- helpers ----------

    def beats_in_range(self, start: float, end: float) -> np.ndarray:
        """Return beat times that fall within [start, end]."""
        mask = (self.beat_times >= start) & (self.beat_times <= end)
        return self.beat_times[mask]

    def energy_at(self, t: float) -> float:
        """Interpolated RMS energy at time t."""
        idx = np.searchsorted(self.energy_times, t)
        idx = min(idx, len(self.energy_envelope) - 1)
        return float(self.energy_envelope[idx])

    def avg_energy_in_range(self, start: float, end: float) -> float:
        mask = (self.energy_times >= start) & (self.energy_times <= end)
        if not np.any(mask):
            return 0.0
        return float(np.mean(self.energy_envelope[mask]))

    def is_peak_moment(self, t: float, window: float = 0.5) -> bool:
        """True if t is within `window` seconds of a dynamic peak."""
        return bool(np.any(np.abs(self.dynamic_peaks - t) < window))


class AudioAnalyzer:
    """
    Wraps librosa to produce an AudioAnalysis from any supported audio file.

    Usage::

        analyzer = AudioAnalyzer()
        analysis = analyzer.analyze("my_song.mp3")
        print(f"BPM: {analysis.bpm:.1f}")
    """

    # Chunk to avoid loading huge files into RAM all at once
    MAX_DURATION_FULL = 600.0   # 10 min — load fully
    HOP_LENGTH = 512
    FRAME_RATE = 10.0           # energy frames per second

    def __init__(self, target_sr: int = 22050) -> None:
        self.target_sr = target_sr

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, audio_path: str | Path, override_bpm: Optional[float] = None) -> AudioAnalysis:
        """
        Load and analyze an audio file.

        Args:
            audio_path: Path to audio file (.mp3, .wav, .flac, .m4a, .ogg).
            override_bpm: If provided, skip BPM detection and use this value.

        Returns:
            AudioAnalysis dataclass.
        """
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        logger.info("Loading audio: %s", path.name)
        y, sr = librosa.load(str(path), sr=self.target_sr, mono=True)
        duration = float(librosa.get_duration(y=y, sr=sr))
        logger.info("Duration: %.1fs  SR: %d Hz", duration, sr)

        # --- BPM & beats ---
        if override_bpm is not None:
            bpm = float(override_bpm)
            bpm_confidence = 1.0
            beat_frames = librosa.frames_to_samples(
                np.arange(0, len(y), int(sr * 60.0 / bpm)),
                hop_length=1,
            )
            beat_times = np.arange(0, duration, 60.0 / bpm)
        else:
            bpm, bpm_confidence, beat_times = self._detect_beats(y, sr)

        # --- Downbeats (every 4 beats) ---
        downbeat_times = beat_times[::4] if len(beat_times) >= 4 else beat_times[:1]

        # --- Energy envelope ---
        hop = max(1, int(sr / self.FRAME_RATE))
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]
        energy_times = librosa.frames_to_time(
            np.arange(len(rms)), sr=sr, hop_length=hop
        )
        # Normalise 0-1
        rms_max = rms.max() if rms.max() > 0 else 1.0
        energy_norm = rms / rms_max

        # --- Dynamic peaks (drops / hooks) ---
        dynamic_peaks = self._find_dynamic_peaks(energy_norm, energy_times)

        analysis = AudioAnalysis(
            file_path=str(path),
            duration=duration,
            bpm=bpm,
            bpm_confidence=bpm_confidence,
            beat_times=beat_times,
            downbeat_times=downbeat_times,
            energy_envelope=energy_norm,
            energy_times=energy_times,
            dynamic_peaks=dynamic_peaks,
            sample_rate=sr,
            suggested_bpm_range=self._bpm_range(bpm),
        )
        logger.info(
            "Analysis complete — BPM: %.1f (conf: %.2f)  beats: %d  peaks: %d",
            bpm, bpm_confidence, len(beat_times), len(dynamic_peaks),
        )
        return analysis

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _detect_beats(self, y: np.ndarray, sr: int) -> tuple[float, float, np.ndarray]:
        """Run beat tracker; return (bpm, confidence, beat_times)."""
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=self.HOP_LENGTH)
        # Primary tempo estimate
        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=self.HOP_LENGTH,
            tightness=100,
        )
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=self.HOP_LENGTH)

        # Confidence: consistency of inter-beat intervals
        if len(beat_times) > 2:
            ibi = np.diff(beat_times)
            cv = ibi.std() / (ibi.mean() + 1e-6)  # coefficient of variation
            confidence = float(np.clip(1.0 - cv, 0.0, 1.0))
        else:
            confidence = 0.5

        bpm = float(np.atleast_1d(tempo)[0])
        return bpm, confidence, beat_times

    @staticmethod
    def _find_dynamic_peaks(energy: np.ndarray, times: np.ndarray,
                            threshold: float = 0.75, min_gap: float = 2.0) -> np.ndarray:
        """
        Return times where energy crosses `threshold` after a period below it.
        Used to detect drops/hooks/choruses.
        """
        peaks: list[float] = []
        last_peak = -min_gap
        above = False
        for i, (t, e) in enumerate(zip(times, energy)):
            if not above and e >= threshold:
                above = True
                if t - last_peak >= min_gap:
                    peaks.append(float(t))
                    last_peak = float(t)
            elif above and e < threshold * 0.7:
                above = False
        return np.array(peaks)

    @staticmethod
    def _bpm_range(bpm: float) -> tuple[int, int]:
        """Return a ±10% BPM bracket."""
        return (int(bpm * 0.9), int(bpm * 1.1))
