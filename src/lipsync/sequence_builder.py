"""
Sequence builder — orchestrates the full pipeline:
  audio segments → prompts → Higgsfield jobs → clip paths
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from ..audio.analyzer import AudioAnalysis
from ..audio.segmenter import AudioSegment
from ..api.higgsfield_client import HiggsfieldClient, GenerationJob
from .prompt_engine import SegmentPrompt

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]  # (done, total, message)


@dataclass
class LipSyncClip:
    """One generated video clip tied to an audio segment."""
    segment_index: int
    start: float
    end: float
    video_path: Optional[Path]    # None until generated
    job_id: Optional[str]
    status: str                   # "pending" | "generating" | "done" | "failed"
    prompt: SegmentPrompt


class SequenceBuilder:
    """
    Generates all Higgsfield clips for a full song concurrently,
    with rate-limiting and retry logic.

    Usage::

        builder = SequenceBuilder(client, image_path, max_concurrent=3)
        clips = await builder.build(analysis, segments, prompts)
    """

    def __init__(
        self,
        client: HiggsfieldClient,
        image_path: str | Path,
        output_dir: str | Path,
        max_concurrent: int = 3,
        max_retries: int = 2,
    ) -> None:
        self.client = client
        self.image_path = Path(image_path)
        self.output_dir = Path(output_dir)
        self.max_concurrent = max_concurrent
        self.max_retries = max_retries
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def build(
        self,
        prompts: list[SegmentPrompt],
        progress_cb: Optional[ProgressCallback] = None,
    ) -> list[LipSyncClip]:
        """
        Generate all video clips concurrently (up to max_concurrent at once).

        Returns list of LipSyncClip in segment order; failed clips have
        video_path=None and status='failed'.
        """
        clips = [
            LipSyncClip(
                segment_index=p.segment_index,
                start=p.start,
                end=p.end,
                video_path=None,
                job_id=None,
                status="pending",
                prompt=p,
            )
            for p in prompts
        ]

        semaphore = asyncio.Semaphore(self.max_concurrent)
        tasks = [
            self._generate_clip(clip, semaphore, progress_cb, len(clips))
            for clip in clips
        ]
        await asyncio.gather(*tasks)

        done = sum(1 for c in clips if c.status == "done")
        failed = sum(1 for c in clips if c.status == "failed")
        logger.info("Sequence complete: %d done, %d failed", done, failed)
        return clips

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _generate_clip(
        self,
        clip: LipSyncClip,
        semaphore: asyncio.Semaphore,
        progress_cb: Optional[ProgressCallback],
        total: int,
    ) -> None:
        async with semaphore:
            for attempt in range(self.max_retries + 1):
                try:
                    clip.status = "generating"
                    logger.info(
                        "Generating clip %d/%d [%.1f–%.1f s] attempt %d",
                        clip.segment_index + 1, total, clip.start, clip.end, attempt + 1,
                    )

                    job: GenerationJob = await self.client.generate_clip(
                        image_path=self.image_path,
                        prompt=clip.prompt.positive_prompt,
                        negative_prompt=clip.prompt.negative_prompt,
                        duration=clip.prompt.duration_seconds,
                        motion_bucket=clip.prompt.motion_bucket,
                    )
                    clip.job_id = job.job_id

                    # Poll until done
                    video_path = await self.client.wait_for_job(
                        job_id=job.job_id,
                        output_path=self.output_dir / f"clip_{clip.segment_index:04d}.mp4",
                        poll_interval=5.0,
                        timeout=300.0,
                    )
                    clip.video_path = video_path
                    clip.status = "done"

                    if progress_cb:
                        done = sum(1 for _ in [clip] if clip.status == "done")
                        progress_cb(clip.segment_index + 1, total, f"Clip {clip.segment_index+1} done")
                    break  # success

                except Exception as e:
                    logger.warning("Clip %d attempt %d failed: %s", clip.segment_index, attempt, e)
                    if attempt == self.max_retries:
                        clip.status = "failed"
                        logger.error("Clip %d permanently failed", clip.segment_index)
                    else:
                        await asyncio.sleep(2 ** attempt)  # exponential backoff
