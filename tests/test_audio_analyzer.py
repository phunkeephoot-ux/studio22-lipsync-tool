"""Tests for AudioAnalyzer and AudioSegmenter."""
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is on path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.audio.analyzer import AudioAnalyzer, AudioAnalysis
from src.audio.segmenter import AudioSegmenter, AudioSegment


# --------------------------------------------------------------------------- #
# Fixtures — synthetic audio (sine wave at known BPM)
# --------------------------------------------------------------------------- #

def _make_synthetic_wav(bpm: float = 90.0, duration: float = 12.0,
                         sr: int = 22050) -> Path:
    """
    Write a temporary WAV file containing a click track at `bpm` so tests
    don't need real audio files.
    """
    import wave, struct

    beat_period = 60.0 / bpm
    click_dur   = 0.02   # seconds per click

    samples = np.zeros(int(sr * duration))

    # Place clicks at beat positions
    t = 0.0
    while t < duration:
        start_idx = int(t * sr)
        end_idx   = min(start_idx + int(click_dur * sr), len(samples))
        # Short sine burst at 1 kHz
        n = end_idx - start_idx
        samples[start_idx:end_idx] = 0.8 * np.sin(
            2 * np.pi * 1000 * np.arange(n) / sr
        )
        t += beat_period

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    with wave.open(tmp.name, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)       # 16-bit
        wf.setframerate(sr)
        pcm = (samples * 32767).astype(np.int16)
        wf.writeframes(pcm.tobytes())
    return Path(tmp.name)


@pytest.fixture(scope="module")
def synthetic_90bpm_wav():
    path = _make_synthetic_wav(bpm=90.0, duration=16.0)
    yield path
    path.unlink(missing_ok=True)


@pytest.fixture(scope="module")
def synthetic_120bpm_wav():
    path = _make_synthetic_wav(bpm=120.0, duration=10.0)
    yield path
    path.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# AudioAnalyzer tests
# --------------------------------------------------------------------------- #

class TestAudioAnalyzer:

    def test_returns_audio_analysis_type(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_90bpm_wav)
        assert isinstance(result, AudioAnalysis)

    def test_bpm_within_tolerance(self, synthetic_90bpm_wav):
        """Auto-detected BPM should be within ±15% of ground truth."""
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_90bpm_wav)
        assert 76 <= result.bpm <= 104, f"Expected ~90 BPM, got {result.bpm:.1f}"

    def test_bpm_override(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_90bpm_wav, override_bpm=120.0)
        assert result.bpm == pytest.approx(120.0)

    def test_beat_times_are_positive(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_90bpm_wav)
        assert all(t >= 0.0 for t in result.beat_times)

    def test_duration_positive(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_90bpm_wav)
        assert result.duration > 0.0

    def test_energy_envelope_normalised(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_90bpm_wav)
        assert result.energy_envelope.max() <= 1.0 + 1e-6
        assert result.energy_envelope.min() >= 0.0 - 1e-6

    def test_file_not_found_raises(self):
        analyzer = AudioAnalyzer()
        with pytest.raises(FileNotFoundError):
            analyzer.analyze("/no/such/file.mp3")

    def test_energy_at_returns_float(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_90bpm_wav)
        e = result.energy_at(1.0)
        assert isinstance(e, float)

    def test_beats_in_range(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_90bpm_wav)
        beats = result.beats_in_range(0.0, 4.0)
        assert len(beats) > 0
        assert all(0.0 <= b <= 4.0 for b in beats)

    def test_downbeat_times_subset_of_beats(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_90bpm_wav)
        # Downbeats should be every 4th beat — fewer than total
        assert len(result.downbeat_times) < len(result.beat_times)

    def test_120bpm_detection(self, synthetic_120bpm_wav):
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_120bpm_wav)
        # 120 BPM ±15%
        assert 102 <= result.bpm <= 138, f"Expected ~120 BPM, got {result.bpm:.1f}"

    def test_suggested_bpm_range(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_90bpm_wav)
        lo, hi = result.suggested_bpm_range
        assert lo < result.bpm < hi

    def test_bpm_confidence_range(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        result = analyzer.analyze(synthetic_90bpm_wav)
        assert 0.0 <= result.bpm_confidence <= 1.0


# --------------------------------------------------------------------------- #
# AudioSegmenter tests
# --------------------------------------------------------------------------- #

class TestAudioSegmenter:

    def test_segments_cover_full_duration(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        analysis = analyzer.analyze(synthetic_90bpm_wav)
        segmenter = AudioSegmenter(clip_duration=4.0)
        segs = segmenter.segment(analysis)
        assert segs[0].start == pytest.approx(0.0, abs=0.5)
        assert segs[-1].end == pytest.approx(analysis.duration, abs=0.5)

    def test_no_segment_too_short(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        analysis = analyzer.analyze(synthetic_90bpm_wav)
        segmenter = AudioSegmenter(clip_duration=4.0)
        segs = segmenter.segment(analysis)
        assert all(s.end - s.start >= segmenter.MIN_CLIP_DURATION for s in segs)

    def test_returns_audio_segment_objects(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        analysis = analyzer.analyze(synthetic_90bpm_wav)
        segmenter = AudioSegmenter()
        segs = segmenter.segment(analysis)
        assert all(isinstance(s, AudioSegment) for s in segs)

    def test_segment_indices_sequential(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        analysis = analyzer.analyze(synthetic_90bpm_wav)
        segmenter = AudioSegmenter()
        segs = segmenter.segment(analysis)
        assert [s.index for s in segs] == list(range(len(segs)))

    def test_energy_values_in_range(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        analysis = analyzer.analyze(synthetic_90bpm_wav)
        segmenter = AudioSegmenter()
        segs = segmenter.segment(analysis)
        assert all(0.0 <= s.avg_energy <= 1.0 for s in segs)

    def test_iter_segments_same_as_segment(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        analysis = analyzer.analyze(synthetic_90bpm_wav)
        segmenter = AudioSegmenter()
        list_result  = segmenter.segment(analysis)
        iter_result  = list(segmenter.iter_segments(analysis))
        assert len(list_result) == len(iter_result)

    def test_longer_clip_duration_fewer_segments(self, synthetic_90bpm_wav):
        analyzer = AudioAnalyzer()
        analysis = analyzer.analyze(synthetic_90bpm_wav)
        seg4 = AudioSegmenter(clip_duration=4.0).segment(analysis)
        seg8 = AudioSegmenter(clip_duration=8.0).segment(analysis)
        assert len(seg4) > len(seg8)
