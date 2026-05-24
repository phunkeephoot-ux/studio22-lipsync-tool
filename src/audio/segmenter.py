"""
Splits audio into fixed-length segments aligned to bar boundaries
so every Higgsfield clip starts on a musical downbeat.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .analyzer import AudioAnalysis


@dataclass
class AudioSegment:
    """One clip's worth of audio metadata."""
    index: int
    start: float          # seconds
    end: float            # seconds
    beats_in_seg: int     # how many beats land in this segment
    avg_energy: float     # 0-1 normalised RMS
    is_peak: bool         # True if a dynamic peak (drop/hook) is inside
    downbeat_start: bool  # True if segment starts on a bar downbeat


class AudioSegmenter:
    """
    Slice an AudioAnalysis into clip-sized segments.

    Default clip length is 4 seconds — tested sweet-spot for Nano Banana Pro 2
    image-to-video generation quality vs. generation time.

    Segments are snapped to the nearest downbeat when possible so the
    generated lip motion stays musically aligned.
    """

    CLIP_DURATION = 4.0        # seconds per clip
    MIN_CLIP_DURATION = 2.0    # discard trailing clips shorter than this

    def __init__(self, clip_duration: float = CLIP_DURATION) -> None:
        self.clip_duration = clip_duration

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def segment(self, analysis: AudioAnalysis) -> list[AudioSegment]:
        """Return a list of AudioSegments covering the full song."""
        segments: list[AudioSegment] = []
        boundaries = self._build_boundaries(analysis)

        for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            if end - start < self.MIN_CLIP_DURATION:
                continue  # discard tiny trailing segment

            beats = analysis.beats_in_range(start, end)
            avg_e = analysis.avg_energy_in_range(start, end)
            is_peak = any(
                start <= p <= end for p in analysis.dynamic_peaks
            )
            on_downbeat = any(
                abs(d - start) < 0.1 for d in analysis.downbeat_times
            )

            segments.append(AudioSegment(
                index=i,
                start=start,
                end=end,
                beats_in_seg=len(beats),
                avg_energy=float(avg_e),
                is_peak=is_peak,
                downbeat_start=on_downbeat,
            ))

        return segments

    def iter_segments(self, analysis: AudioAnalysis) -> Iterator[AudioSegment]:
        yield from self.segment(analysis)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_boundaries(self, analysis: AudioAnalysis) -> np.ndarray:
        """
        Build clip boundaries aligned to downbeats where possible.

        Strategy:
          1. Generate regular grid at `clip_duration` intervals.
          2. Snap each boundary to the nearest downbeat if within 0.3 s.
        """
        n_clips = math.ceil(analysis.duration / self.clip_duration)
        grid = np.linspace(0.0, analysis.duration, n_clips + 1)

        snapped = grid.copy()
        for i, t in enumerate(grid):
            if len(analysis.downbeat_times) == 0:
                break
            nearest_idx = int(np.argmin(np.abs(analysis.downbeat_times - t)))
            nearest = float(analysis.downbeat_times[nearest_idx])
            if abs(nearest - t) < 0.3:
                snapped[i] = nearest

        # Ensure strictly increasing and within duration
        prev = 0.0
        clean: list[float] = [0.0]
        for v in snapped[1:]:
            if v > prev + 0.5:
                clean.append(min(float(v), analysis.duration))
                prev = clean[-1]
        if clean[-1] < analysis.duration:
            clean.append(analysis.duration)

        return np.array(clean)
