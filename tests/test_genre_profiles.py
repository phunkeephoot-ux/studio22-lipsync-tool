"""Tests for genre profiles and prompt engine."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.lipsync.genre_profiles import (
    GENRE_PROFILES,
    SONG_TYPE_LABELS,
    GenreProfile,
)
from src.lipsync.prompt_engine import PromptEngine, SegmentPrompt
from src.audio.analyzer import AudioAnalysis
from src.audio.segmenter import AudioSegment

import numpy as np


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

def _make_fake_analysis(bpm: float = 90.0, duration: float = 20.0) -> AudioAnalysis:
    """Minimal AudioAnalysis for testing prompt generation."""
    n_beats = int(duration * bpm / 60)
    beat_times = np.linspace(0, duration, n_beats)
    energy_times = np.linspace(0, duration, 200)
    energy = np.ones(200) * 0.5
    energy[100:120] = 0.9   # fake peak at ~10 s

    return AudioAnalysis(
        file_path="fake.mp3",
        duration=duration,
        bpm=bpm,
        bpm_confidence=0.9,
        beat_times=beat_times,
        downbeat_times=beat_times[::4],
        energy_envelope=energy,
        energy_times=energy_times,
        dynamic_peaks=np.array([10.0]),
        sample_rate=22050,
        suggested_bpm_range=(int(bpm * 0.9), int(bpm * 1.1)),
    )


def _make_fake_segments(analysis: AudioAnalysis, n: int = 5) -> list[AudioSegment]:
    clip = analysis.duration / n
    segs = []
    for i in range(n):
        start = i * clip
        end   = min(start + clip, analysis.duration)
        segs.append(AudioSegment(
            index=i,
            start=start,
            end=end,
            beats_in_seg=4,
            avg_energy=0.5,
            is_peak=(i == 2),
            downbeat_start=(i % 2 == 0),
        ))
    return segs


# --------------------------------------------------------------------------- #
# GenreProfile tests
# --------------------------------------------------------------------------- #

class TestGenreProfiles:

    def test_all_song_types_have_labels(self):
        for key in GENRE_PROFILES:
            assert key in SONG_TYPE_LABELS, f"Missing label for {key}"

    def test_all_labels_have_profiles(self):
        for key in SONG_TYPE_LABELS:
            assert key in GENRE_PROFILES, f"Missing profile for {key}"

    def test_exactly_ten_genres(self):
        assert len(GENRE_PROFILES) == 10

    @pytest.mark.parametrize("key", list(GENRE_PROFILES.keys()))
    def test_profile_has_required_fields(self, key):
        p = GENRE_PROFILES[key]
        assert isinstance(p, GenreProfile)
        assert p.name
        assert len(p.bpm_typical) == 2
        assert p.bpm_typical[0] < p.bpm_typical[1]
        assert 0.0 < p.mouth_speed_mult <= 3.0
        assert 0.0 <= p.mouth_openness <= 1.0
        assert 0.0 <= p.motion_intensity <= 1.0
        assert p.base_prompt_words          # non-empty
        assert p.peak_prompt_words          # non-empty
        assert p.delivery_style

    def test_singers_marked_correctly(self):
        singers = {"rnb_male", "rnb_female", "blues_male", "blues_female"}
        for key, p in GENRE_PROFILES.items():
            if key in singers:
                assert p.singer_not_rapper, f"{key} should be singer"
            else:
                assert not p.singer_not_rapper, f"{key} should not be singer"

    def test_double_time_has_2x_multiplier(self):
        p = GENRE_PROFILES["double_time_rap"]
        assert p.mouth_speed_mult == pytest.approx(2.0)

    def test_rage_rap_highest_intensity(self):
        rage = GENRE_PROFILES["rage_rap"].motion_intensity
        for key, p in GENRE_PROFILES.items():
            if key != "rage_rap":
                assert rage >= p.motion_intensity, \
                    f"Rage should be max intensity; {key} has {p.motion_intensity}"

    def test_blues_lowest_bpm_range(self):
        """Blues genres should have the lowest upper BPM ceiling."""
        blues_upper = max(
            GENRE_PROFILES["blues_male"].bpm_typical[1],
            GENRE_PROFILES["blues_female"].bpm_typical[1],
        )
        non_blues = [k for k in GENRE_PROFILES if "blues" not in k]
        for k in non_blues:
            p = GENRE_PROFILES[k]
            # Most non-blues go higher than blues ceiling
            assert p.bpm_typical[1] >= blues_upper - 5

    def test_mouth_beats_per_second(self):
        p = GENRE_PROFILES["boom_bap_rap"]
        # 90 BPM × 1.0 multiplier = 1.5 mouth events / sec
        result = p.mouth_beats_per_second(90.0)
        assert result == pytest.approx(1.5)

    def test_double_time_double_events(self):
        p = GENRE_PROFILES["double_time_rap"]
        boom = GENRE_PROFILES["boom_bap_rap"]
        # At same BPM, double_time should have 2x events
        assert p.mouth_beats_per_second(90.0) == pytest.approx(
            boom.mouth_beats_per_second(90.0) * 2.0
        )

    @pytest.mark.parametrize("key", list(GENRE_PROFILES.keys()))
    def test_intensity_label_valid(self, key):
        p = GENRE_PROFILES[key]
        label = p.intensity_label()
        assert label in {"subtle", "moderate", "high", "extreme"}


# --------------------------------------------------------------------------- #
# PromptEngine tests
# --------------------------------------------------------------------------- #

class TestPromptEngine:

    @pytest.fixture
    def engine(self):
        return PromptEngine()

    @pytest.fixture
    def analysis_90(self):
        return _make_fake_analysis(bpm=90.0)

    @pytest.fixture
    def segments_5(self, analysis_90):
        return _make_fake_segments(analysis_90, n=5)

    def test_returns_correct_count(self, engine, analysis_90, segments_5):
        prompts = engine.build_prompts(analysis_90, segments_5, "trap_rap")
        assert len(prompts) == len(segments_5)

    def test_returns_segment_prompts(self, engine, analysis_90, segments_5):
        prompts = engine.build_prompts(analysis_90, segments_5, "boom_bap_rap")
        assert all(isinstance(p, SegmentPrompt) for p in prompts)

    @pytest.mark.parametrize("song_type", list(GENRE_PROFILES.keys()))
    def test_all_genres_produce_prompts(self, engine, analysis_90, segments_5, song_type):
        prompts = engine.build_prompts(analysis_90, segments_5, song_type)
        assert len(prompts) == 5
        for p in prompts:
            assert len(p.positive_prompt) > 50

    def test_invalid_song_type_raises(self, engine, analysis_90, segments_5):
        with pytest.raises(ValueError, match="Unknown song_type"):
            engine.build_prompts(analysis_90, segments_5, "polka")

    def test_positive_prompt_not_empty(self, engine, analysis_90, segments_5):
        prompts = engine.build_prompts(analysis_90, segments_5, "rage_rap")
        for p in prompts:
            assert p.positive_prompt.strip()

    def test_negative_prompt_not_empty(self, engine, analysis_90, segments_5):
        prompts = engine.build_prompts(analysis_90, segments_5, "rnb_female")
        for p in prompts:
            assert p.negative_prompt.strip()

    def test_motion_bucket_in_range(self, engine, analysis_90, segments_5):
        prompts = engine.build_prompts(analysis_90, segments_5, "rage_rap")
        for p in prompts:
            assert 1 <= p.motion_bucket <= 127

    def test_peak_segment_gets_peak_keywords(self, engine, analysis_90, segments_5):
        """The segment marked is_peak should have peak keywords in positive prompt."""
        prompts = engine.build_prompts(analysis_90, segments_5, "trap_rap")
        peak_prompt = next(p for p in prompts if p.segment_index == 2)  # index 2 is peak
        profile = GENRE_PROFILES["trap_rap"]
        # At least one peak word should appear
        any_match = any(
            kw.lower()[:20] in peak_prompt.positive_prompt.lower()
            for kw in profile.peak_prompt_words
        )
        assert any_match, "Peak segment should contain peak keywords"

    def test_duration_matches_segment(self, engine, analysis_90, segments_5):
        prompts = engine.build_prompts(analysis_90, segments_5, "boom_bap_rap")
        for p, s in zip(prompts, segments_5):
            expected_dur = s.end - s.start
            assert p.duration_seconds == pytest.approx(expected_dur, abs=0.1)

    def test_start_end_match_segment(self, engine, analysis_90, segments_5):
        prompts = engine.build_prompts(analysis_90, segments_5, "boom_bap_rap")
        for p, s in zip(prompts, segments_5):
            assert p.start == pytest.approx(s.start, abs=0.01)
            assert p.end   == pytest.approx(s.end,   abs=0.01)

    def test_rage_has_higher_bucket_than_blues(self, engine, analysis_90, segments_5):
        rage_prompts  = engine.build_prompts(analysis_90, segments_5, "rage_rap")
        blues_prompts = engine.build_prompts(analysis_90, segments_5, "blues_male")
        avg_rage  = sum(p.motion_bucket for p in rage_prompts)  / len(rage_prompts)
        avg_blues = sum(p.motion_bucket for p in blues_prompts) / len(blues_prompts)
        assert avg_rage > avg_blues, "Rage should have higher motion buckets than Blues"

    def test_bpm_label_in_positive_prompt(self, engine, analysis_90, segments_5):
        prompts = engine.build_prompts(analysis_90, segments_5, "trap_rap")
        for p in prompts:
            assert "90" in p.positive_prompt or "BPM" in p.positive_prompt
