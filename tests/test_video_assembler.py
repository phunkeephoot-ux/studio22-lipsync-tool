"""Tests for VideoAssembler (requires ffmpeg installed)."""
import subprocess
import shutil
import tempfile
import wave
import struct
from pathlib import Path

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.video.assembler import VideoAssembler


# --------------------------------------------------------------------------- #
# Skip if ffmpeg not available
# --------------------------------------------------------------------------- #

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not installed"
)


# --------------------------------------------------------------------------- #
# Helpers to create minimal test files
# --------------------------------------------------------------------------- #

def _make_test_wav(path: Path, duration: float = 2.0, sr: int = 22050) -> Path:
    """Create a minimal WAV file."""
    n = int(sr * duration)
    samples = (np.sin(2 * np.pi * 440 * np.arange(n) / sr) * 16000).astype(np.int16)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def _make_test_mp4(path: Path, duration: float = 2.0, fps: int = 24,
                   width: int = 64, height: int = 64) -> Path:
    """Create a minimal solid-colour MP4 using ffmpeg."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi",
        "-i", f"color=c=blue:s={width}x{height}:r={fps}",
        "-t", str(duration),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-an",
        str(path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return path


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

class TestVideoAssembler:

    @pytest.fixture(autouse=True)
    def tmp(self, tmp_path):
        self.tmp = tmp_path

    def test_ffmpeg_detected(self):
        """Assembler init should succeed when ffmpeg is available."""
        assembler = VideoAssembler()
        assert assembler is not None

    def test_assemble_two_clips(self):
        """Assembling 2 valid clips + audio should produce an MP4."""
        assembler = VideoAssembler()
        clip1 = _make_test_mp4(self.tmp / "clip1.mp4", duration=2.0)
        clip2 = _make_test_mp4(self.tmp / "clip2.mp4", duration=2.0)
        audio = _make_test_wav(self.tmp / "song.wav", duration=8.0)
        output = self.tmp / "out.mp4"

        result = assembler.assemble(
            clips=[clip1, clip2],
            clip_durations=[2.0, 2.0],
            audio_path=audio,
            output_path=output,
        )
        assert result.exists()
        assert result.stat().st_size > 1000

    def test_assemble_with_missing_clip_placeholder(self):
        """A None clip should be replaced by a black placeholder frame."""
        assembler = VideoAssembler()
        clip1 = _make_test_mp4(self.tmp / "clip1.mp4", duration=2.0)
        audio = _make_test_wav(self.tmp / "song.wav", duration=8.0)
        output = self.tmp / "out_placeholder.mp4"

        result = assembler.assemble(
            clips=[clip1, None, clip1],   # middle clip is missing
            clip_durations=[2.0, 2.0, 2.0],
            audio_path=audio,
            output_path=output,
        )
        assert result.exists()

    def test_mismatched_lengths_raises(self):
        assembler = VideoAssembler()
        with pytest.raises(ValueError, match="same length"):
            assembler.assemble(
                clips=[None, None],
                clip_durations=[2.0],   # wrong length
                audio_path="fake.wav",
                output_path=self.tmp / "x.mp4",
            )

    def test_output_is_mp4(self):
        assembler = VideoAssembler()
        clip1 = _make_test_mp4(self.tmp / "clip.mp4", duration=3.0)
        audio = _make_test_wav(self.tmp / "song.wav", duration=6.0)
        output = self.tmp / "video.mp4"

        result = assembler.assemble(
            clips=[clip1],
            clip_durations=[3.0],
            audio_path=audio,
            output_path=output,
        )
        # FFprobe check
        probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_format", str(result)],
            capture_output=True, text=True
        )
        assert "mp4" in probe.stdout.lower() or probe.returncode == 0

    def test_video_dimensions_helper(self):
        assembler = VideoAssembler()
        clip = _make_test_mp4(self.tmp / "dim_clip.mp4", width=128, height=128)
        w, h = assembler._video_dimensions(clip)
        assert w == 128
        assert h == 128

    def test_video_dimensions_nonexistent_returns_default(self):
        assembler = VideoAssembler()
        w, h = assembler._video_dimensions(Path("/no/such/file.mp4"))
        assert w == 1080 and h == 1080
