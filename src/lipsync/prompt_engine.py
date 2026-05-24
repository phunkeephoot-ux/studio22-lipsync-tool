"""
Prompt engine — crafts Nano Banana Pro 2 image-to-video prompts
for each audio segment based on genre profile + BPM + energy data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..audio.analyzer import AudioAnalysis
from ..audio.segmenter import AudioSegment
from .genre_profiles import GENRE_PROFILES, GenreProfile


@dataclass
class SegmentPrompt:
    """Fully resolved prompt for one video clip."""
    segment_index: int
    start: float
    end: float
    positive_prompt: str
    negative_prompt: str
    motion_bucket: int       # 1-127 — Higgsfield/SVD motion strength
    duration_seconds: float


class PromptEngine:
    """
    Converts genre profiles + audio analysis into per-segment generation prompts.

    The resulting prompts are optimised for Higgsfield Nano Banana Pro 2
    (image-to-video), which expects:
      • A detailed positive description of what the subject should be doing.
      • A negative prompt listing things to avoid.
      • A motion bucket (motion intensity) integer.
    """

    # Negative prompt applied to all segments
    BASE_NEGATIVE = (
        "static, frozen, no movement, blurry mouth, distorted face, "
        "extra limbs, deformed, text, watermark, ugly, bad anatomy"
    )

    # Motion bucket ranges mapped to intensity labels
    MOTION_BUCKETS = {
        "subtle":   (15, 40),
        "moderate": (40, 70),
        "high":     (70, 100),
        "extreme":  (100, 127),
    }

    def __init__(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_prompts(
        self,
        analysis: AudioAnalysis,
        segments: list[AudioSegment],
        song_type: str,
    ) -> list[SegmentPrompt]:
        """
        Generate one SegmentPrompt per AudioSegment.

        Args:
            analysis:  Full AudioAnalysis for the song.
            segments:  List of AudioSegments from the segmenter.
            song_type: One of the keys in GENRE_PROFILES.

        Returns:
            List of SegmentPrompts (same length as segments).
        """
        if song_type not in GENRE_PROFILES:
            raise ValueError(
                f"Unknown song_type '{song_type}'. "
                f"Valid: {list(GENRE_PROFILES.keys())}"
            )
        profile = GENRE_PROFILES[song_type]

        prompts: list[SegmentPrompt] = []
        for seg in segments:
            prompt = self._build_one(analysis, seg, profile)
            prompts.append(prompt)
        return prompts

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_one(
        self,
        analysis: AudioAnalysis,
        seg: AudioSegment,
        profile: GenreProfile,
    ) -> SegmentPrompt:
        bpm = analysis.bpm
        duration = seg.end - seg.start
        mouth_events_per_sec = profile.mouth_beats_per_second(bpm)
        intensity_label = profile.intensity_label()

        # ---- Positive prompt construction ----
        parts: list[str] = []

        # 1. Core delivery description
        parts.append(profile.delivery_style)

        # 2. BPM-calibrated speed descriptor
        speed_descriptor = self._speed_label(mouth_events_per_sec)
        parts.append(
            f"mouth moving at {speed_descriptor} pace ({bpm:.0f} BPM rhythm)"
        )

        # 3. Mouth openness
        openness = self._openness_label(profile.mouth_openness)
        parts.append(f"{openness} mouth opening on syllables")

        # 4. Head/body motion
        parts.append(f"head movement: {profile.head_motion}")

        # 5. Expression
        parts.append(f"facial expression: {profile.expression}")

        # 6. Base genre-specific keywords
        parts.extend(profile.base_prompt_words)

        # 7. Energy-based modulation
        energy_desc = self._energy_descriptor(seg.avg_energy)
        parts.append(f"performance energy level: {energy_desc}")

        # 8. Peak behaviour if this is a hot segment
        if seg.is_peak and profile.peak_prompt_words:
            parts.extend(profile.peak_prompt_words)
            parts.append(profile.peak_behavior)

        # 9. Temporal anchors
        if seg.downbeat_start:
            parts.append("starts precisely on the bar downbeat")

        # 10. Technical quality tags
        parts += [
            "photorealistic face",
            "natural skin texture",
            "smooth motion",
            "4K quality",
            "cinematic lighting",
        ]

        positive = ", ".join(p.strip() for p in parts if p.strip())

        # ---- Negative prompt ----
        neg_extra = []
        if profile.singer_not_rapper:
            neg_extra.append("rapping motion, nodding aggressively")
        else:
            neg_extra.append("singing smoothly, eyes closed dreamily")
        if profile.motion_intensity > 0.8:
            neg_extra.append("calm expression, still posture")

        negative = self.BASE_NEGATIVE
        if neg_extra:
            negative = negative + ", " + ", ".join(neg_extra)

        # ---- Motion bucket ----
        lo, hi = self.MOTION_BUCKETS[intensity_label]
        # Boost if it's a peak segment
        energy_boost = int(seg.avg_energy * 20)
        raw_bucket = lo + ((hi - lo) // 2) + energy_boost
        motion_bucket = int(min(max(raw_bucket, lo), 127))

        return SegmentPrompt(
            segment_index=seg.index,
            start=seg.start,
            end=seg.end,
            positive_prompt=positive,
            negative_prompt=negative,
            motion_bucket=motion_bucket,
            duration_seconds=duration,
        )

    @staticmethod
    def _speed_label(events_per_sec: float) -> str:
        if events_per_sec >= 5.0:
            return "extremely rapid machine-gun"
        if events_per_sec >= 3.5:
            return "very fast energetic"
        if events_per_sec >= 2.5:
            return "fast rhythmic"
        if events_per_sec >= 1.5:
            return "moderate steady"
        if events_per_sec >= 0.8:
            return "slow deliberate"
        return "very slow soulful"

    @staticmethod
    def _openness_label(openness: float) -> str:
        if openness >= 0.90:
            return "fully wide-open jaw"
        if openness >= 0.70:
            return "large wide"
        if openness >= 0.50:
            return "medium"
        if openness >= 0.30:
            return "slight"
        return "barely parted"

    @staticmethod
    def _energy_descriptor(avg_energy: float) -> str:
        if avg_energy >= 0.85:
            return "maximum explosive"
        if avg_energy >= 0.65:
            return "high intense"
        if avg_energy >= 0.40:
            return "moderate building"
        if avg_energy >= 0.20:
            return "calm controlled"
        return "very quiet introspective"
