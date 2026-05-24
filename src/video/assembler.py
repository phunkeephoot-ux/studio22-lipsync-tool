"""
Video assembler — uses FFmpeg to:
  1. Concatenate all generated clip files in order.
  2. Mix the original audio track onto the final video.
  3. Handle missing/failed clips with silent placeholder frames.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class VideoAssembler:
    """
    Assembles a list of video clips + one audio file into a final music video.

    Requires ``ffmpeg`` (and ``ffprobe``) to be installed and on PATH.
    Install: ``brew install ffmpeg`` or ``apt install ffmpeg``
    """

    DEFAULT_FPS = 24
    DEFAULT_CRF = 18          # quality 0 (lossless) – 51 (worst)
    PLACEHOLDER_COLOR = "black"  # colour for missing clip placeholders

    def __init__(self, ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str = "ffprobe") -> None:
        self.ffmpeg = ffmpeg_bin
        self.ffprobe = ffprobe_bin
        self._check_ffmpeg()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assemble(
        self,
        clips: list[Optional[Path]],    # list of clip paths, None = missing/failed
        clip_durations: list[float],     # duration of each clip in seconds
        audio_path: str | Path,
        output_path: str | Path,
        fps: int = DEFAULT_FPS,
        crf: int = DEFAULT_CRF,
        resolution: Optional[str] = None,   # e.g. "1080x1080" — None = keep source
    ) -> Path:
        """
        Assemble clips + audio into one final MP4.

        Args:
            clips:          Ordered list of clip file paths (None for failed clips).
            clip_durations: Duration of each clip in seconds (must match len(clips)).
            audio_path:     Original song file to mux as audio.
            output_path:    Destination .mp4 path.
            fps:            Output frame rate.
            crf:            FFmpeg CRF quality value.
            resolution:     Force output resolution "WxH" (None = use first clip).

        Returns:
            Path to assembled video.
        """
        if len(clips) != len(clip_durations):
            raise ValueError("clips and clip_durations must have the same length")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        audio_path = Path(audio_path)

        with tempfile.TemporaryDirectory(prefix="lipsync_assemble_") as tmp:
            tmp_dir = Path(tmp)

            # 1. Resolve each clip (replace missing with placeholder)
            resolved = self._resolve_clips(clips, clip_durations, fps, tmp_dir)

            # 2. Build concat list
            concat_file = tmp_dir / "concat.txt"
            self._write_concat_list(resolved, concat_file)

            # 3. Concat → intermediate (no audio)
            intermediate = tmp_dir / "concat_out.mp4"
            self._ffmpeg_concat(concat_file, intermediate, fps, crf, resolution)

            # 4. Mux audio
            self._ffmpeg_mux_audio(intermediate, audio_path, output_path, crf)

        logger.info("✅ Final video: %s  (%.0f MB)",
                    output_path, output_path.stat().st_size / 1e6)
        return output_path

    # ------------------------------------------------------------------
    # Concat list
    # ------------------------------------------------------------------

    @staticmethod
    def _write_concat_list(clip_paths: list[Path], dest: Path) -> None:
        lines = []
        for p in clip_paths:
            # FFmpeg concat demuxer needs absolute paths with escaped chars
            safe = str(p.resolve()).replace("'", r"\'")
            lines.append(f"file '{safe}'")
        dest.write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------
    # Missing clip → placeholder
    # ------------------------------------------------------------------

    def _resolve_clips(
        self,
        clips: list[Optional[Path]],
        durations: list[float],
        fps: int,
        tmp_dir: Path,
    ) -> list[Path]:
        resolved: list[Path] = []
        first_valid = next((c for c in clips if c and c.exists()), None)
        # Infer dimensions from first valid clip
        width, height = self._video_dimensions(first_valid) if first_valid else (1080, 1080)

        for i, (clip, dur) in enumerate(zip(clips, durations)):
            if clip and clip.exists():
                resolved.append(clip)
            else:
                logger.warning("Clip %d missing — generating placeholder", i)
                placeholder = tmp_dir / f"placeholder_{i:04d}.mp4"
                self._generate_placeholder(placeholder, dur, fps, width, height)
                resolved.append(placeholder)
        return resolved

    def _generate_placeholder(
        self, dest: Path, duration: float, fps: int, width: int, height: int
    ) -> None:
        cmd = [
            self.ffmpeg, "-y",
            "-f", "lavfi",
            "-i", f"color=c={self.PLACEHOLDER_COLOR}:s={width}x{height}:r={fps}",
            "-t", str(duration),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-an",
            str(dest),
        ]
        self._run(cmd)

    def _video_dimensions(self, clip: Optional[Path]) -> tuple[int, int]:
        if not clip or not clip.exists():
            return (1080, 1080)
        cmd = [
            self.ffprobe, "-v", "quiet",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=p=0",
            str(clip),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            parts = result.stdout.strip().split(",")
            if len(parts) >= 2:
                return (int(parts[0]), int(parts[1]))
        return (1080, 1080)

    # ------------------------------------------------------------------
    # FFmpeg calls
    # ------------------------------------------------------------------

    def _ffmpeg_concat(
        self,
        concat_file: Path,
        output: Path,
        fps: int,
        crf: int,
        resolution: Optional[str],
    ) -> None:
        vf = f"fps={fps}"
        if resolution:
            w, h = resolution.split("x")
            vf += f",scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"

        cmd = [
            self.ffmpeg, "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
            "-vf", vf,
            "-c:v", "libx264",
            "-crf", str(crf),
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-an",
            str(output),
        ]
        self._run(cmd)
        logger.info("Concat → %s", output.name)

    def _ffmpeg_mux_audio(
        self, video: Path, audio: Path, output: Path, crf: int
    ) -> None:
        cmd = [
            self.ffmpeg, "-y",
            "-i", str(video),
            "-i", str(audio),
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "320k",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",           # trim to whichever ends first
            str(output),
        ]
        self._run(cmd)
        logger.info("Muxed audio → %s", output.name)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _run(self, cmd: list[str]) -> None:
        logger.debug("Running: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg error:\n{result.stderr[-1500:]}"
            )

    def _check_ffmpeg(self) -> None:
        if not shutil.which(self.ffmpeg):
            raise EnvironmentError(
                "ffmpeg not found. Install with:\n"
                "  macOS:  brew install ffmpeg\n"
                "  Ubuntu: sudo apt install ffmpeg"
            )
