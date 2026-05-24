"""
Higgsfield API client — wraps the REST API for Nano Banana Pro 2
image-to-video generation with full async support.

Docs: https://docs.higgsfield.ai
"""
from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import mimetypes

import httpx

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #

@dataclass
class GenerationJob:
    job_id: str
    status: str       # "queued" | "processing" | "completed" | "failed"
    model: str
    created_at: str
    video_url: Optional[str] = None
    error: Optional[str] = None


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #

class HiggsfieldClient:
    """
    Async HTTP client for Higgsfield AI generation API.

    Supports:
      • Nano Banana Pro 2 (primary — image-to-video lip sync)
      • Fallback to Nano Banana 2 if Pro 2 unavailable

    Usage::

        async with HiggsfieldClient() as client:
            job = await client.generate_clip(image_path, prompt, ...)
            path = await client.wait_for_job(job.job_id, out_path)
    """

    BASE_URL = "https://api.higgsfield.ai/v1"
    MODEL_PRIMARY   = "nano_banana_pro_2"
    MODEL_FALLBACK  = "nano_banana_2"

    # Max clip duration accepted by the model (seconds)
    MAX_CLIP_DURATION = 8.0
    MIN_CLIP_DURATION = 2.0

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("HIGGSFIELD_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "HIGGSFIELD_API_KEY env var not set. "
                "Get your key at https://higgsfield.ai"
            )
        self._client: Optional[httpx.AsyncClient] = None
        self.timeout = timeout

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "HiggsfieldClient":
        self._client = httpx.AsyncClient(
            base_url=self.BASE_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        return self

    async def __aexit__(self, *_) -> None:
        if self._client:
            await self._client.aclose()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def generate_clip(
        self,
        image_path: str | Path,
        prompt: str,
        negative_prompt: str = "",
        duration: float = 4.0,
        motion_bucket: int = 60,
        fps: int = 24,
        seed: Optional[int] = None,
        model: Optional[str] = None,
    ) -> GenerationJob:
        """
        Submit an image-to-video generation job.

        Args:
            image_path:      Reference artist image (.jpg/.png/.webp).
            prompt:          Positive motion/action prompt.
            negative_prompt: Things to avoid in the generation.
            duration:        Clip length in seconds (clamped 2-8 s).
            motion_bucket:   Motion intensity 1-127.
            fps:             Output frame rate (24 or 30).
            seed:            Reproducibility seed (None = random).
            model:           Override model ID (default: nano_banana_pro_2).

        Returns:
            GenerationJob with job_id for polling.
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        duration = float(max(self.MIN_CLIP_DURATION, min(duration, self.MAX_CLIP_DURATION)))
        motion_bucket = int(max(1, min(motion_bucket, 127)))
        chosen_model = model or self.MODEL_PRIMARY

        logger.debug("Submitting job — model: %s  duration: %.1fs", chosen_model, duration)

        mime, _ = mimetypes.guess_type(str(image_path))
        mime = mime or "image/jpeg"

        payload = {
            "model": chosen_model,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "duration": duration,
            "motion_bucket_id": motion_bucket,
            "fps": fps,
        }
        if seed is not None:
            payload["seed"] = seed

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        files = {"image": (image_path.name, image_bytes, mime)}

        try:
            resp = await self._post("/generate/video", data=payload, files=files)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 422 and chosen_model == self.MODEL_PRIMARY:
                logger.warning("Primary model unavailable, falling back to %s", self.MODEL_FALLBACK)
                payload["model"] = self.MODEL_FALLBACK
                files = {"image": (image_path.name, image_bytes, mime)}
                resp = await self._post("/generate/video", data=payload, files=files)
            else:
                raise

        data = resp.json()
        return GenerationJob(
            job_id=data["id"],
            status=data.get("status", "queued"),
            model=data.get("model", chosen_model),
            created_at=data.get("created_at", ""),
        )

    async def get_job_status(self, job_id: str) -> GenerationJob:
        """Poll status of an existing generation job."""
        resp = await self._get(f"/jobs/{job_id}")
        data = resp.json()
        return GenerationJob(
            job_id=data["id"],
            status=data.get("status", "unknown"),
            model=data.get("model", ""),
            created_at=data.get("created_at", ""),
            video_url=data.get("video_url"),
            error=data.get("error"),
        )

    async def wait_for_job(
        self,
        job_id: str,
        output_path: Path,
        poll_interval: float = 5.0,
        timeout: float = 300.0,
    ) -> Path:
        """
        Poll until job is complete, then download video to output_path.

        Raises:
            TimeoutError: if job doesn't complete within `timeout` seconds.
            RuntimeError: if job fails on the API side.
        """
        elapsed = 0.0
        while elapsed < timeout:
            job = await self.get_job_status(job_id)
            logger.debug("Job %s status: %s", job_id[:8], job.status)

            if job.status == "completed":
                if not job.video_url:
                    raise RuntimeError(f"Job {job_id} completed but no video_url")
                await self._download(job.video_url, output_path)
                return output_path

            if job.status == "failed":
                raise RuntimeError(
                    f"Job {job_id} failed: {job.error or 'unknown error'}"
                )

            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

        raise TimeoutError(f"Job {job_id} did not complete within {timeout}s")

    async def list_models(self) -> list[dict]:
        """Return available models from the API."""
        resp = await self._get("/models")
        return resp.json().get("models", [])

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    async def _get(self, path: str) -> httpx.Response:
        if not self._client:
            raise RuntimeError("Client not started — use async with HiggsfieldClient()")
        resp = await self._client.get(path)
        resp.raise_for_status()
        return resp

    async def _post(
        self,
        path: str,
        data: Optional[dict] = None,
        files: Optional[dict] = None,
        json: Optional[dict] = None,
    ) -> httpx.Response:
        if not self._client:
            raise RuntimeError("Client not started — use async with HiggsfieldClient()")
        resp = await self._client.post(path, data=data, files=files, json=json)
        resp.raise_for_status()
        return resp

    async def _download(self, url: str, output_path: Path) -> None:
        """Stream-download a video URL to disk."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        async with httpx.AsyncClient(timeout=120.0) as dl:
            async with dl.stream("GET", url) as resp:
                resp.raise_for_status()
                with open(output_path, "wb") as f:
                    async for chunk in resp.aiter_bytes(chunk_size=65536):
                        f.write(chunk)
        logger.info("Downloaded %s → %s", url[:60], output_path.name)
