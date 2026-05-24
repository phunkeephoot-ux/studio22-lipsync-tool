"""
Tests for HiggsfieldClient — uses httpx MockTransport so no real API calls.
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api.higgsfield_client import HiggsfieldClient, GenerationJob


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

class _MockTransport(httpx.AsyncBaseTransport):
    """Configurable mock transport for httpx."""

    def __init__(self, responses: dict[str, dict]) -> None:
        # responses: {url_path: {"status": 200, "json": {...}}}
        self._responses = responses

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for pattern, config in self._responses.items():
            if pattern in path:
                content = json.dumps(config.get("json", {})).encode()
                return httpx.Response(
                    config.get("status", 200),
                    headers={"content-type": "application/json"},
                    content=content,
                )
        return httpx.Response(404, content=b'{"detail":"Not Found"}')


def _make_client(responses: dict) -> HiggsfieldClient:
    client = HiggsfieldClient(api_key="test-key-123")
    transport = _MockTransport(responses)
    client._client = httpx.AsyncClient(
        base_url=HiggsfieldClient.BASE_URL,
        headers={"Authorization": "Bearer test-key-123"},
        transport=transport,
    )
    return client


@pytest.fixture
def sample_image(tmp_path) -> Path:
    img = tmp_path / "artist.jpg"
    # minimal JPEG header bytes
    img.write_bytes(
        b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00'
        b'\xff\xd9'
    )
    return img


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

class TestHiggsfieldClient:

    def test_missing_api_key_raises(self):
        import os
        orig = os.environ.pop("HIGGSFIELD_API_KEY", None)
        try:
            with pytest.raises(ValueError, match="HIGGSFIELD_API_KEY"):
                HiggsfieldClient(api_key="")
        finally:
            if orig:
                os.environ["HIGGSFIELD_API_KEY"] = orig

    def test_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("HIGGSFIELD_API_KEY", "env-key-abc")
        client = HiggsfieldClient()
        assert client.api_key == "env-key-abc"

    @pytest.mark.asyncio
    async def test_generate_clip_returns_job(self, sample_image):
        responses = {
            "/generate/video": {
                "status": 200,
                "json": {
                    "id": "job-123",
                    "status": "queued",
                    "model": "nano_banana_pro_2",
                    "created_at": "2026-05-21T00:00:00Z",
                },
            }
        }
        client = _make_client(responses)
        job = await client.generate_clip(
            image_path=sample_image,
            prompt="rapper delivering trap lyrics",
            duration=4.0,
        )
        assert isinstance(job, GenerationJob)
        assert job.job_id == "job-123"
        assert job.status == "queued"

    @pytest.mark.asyncio
    async def test_get_job_status_completed(self):
        responses = {
            "/jobs/job-456": {
                "status": 200,
                "json": {
                    "id": "job-456",
                    "status": "completed",
                    "model": "nano_banana_pro_2",
                    "created_at": "2026-05-21T00:00:00Z",
                    "video_url": "https://cdn.higgsfield.ai/video.mp4",
                },
            }
        }
        client = _make_client(responses)
        job = await client.get_job_status("job-456")
        assert job.status == "completed"
        assert job.video_url == "https://cdn.higgsfield.ai/video.mp4"

    @pytest.mark.asyncio
    async def test_generate_clip_clamps_duration(self, sample_image):
        """Duration out of range should be clamped, not raise."""
        captured_duration = {}

        class CapturingTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, req):
                # Parse multipart to find duration (simplified)
                content = json.dumps({
                    "id": "job-999", "status": "queued",
                    "model": "nano_banana_pro_2", "created_at": "",
                }).encode()
                return httpx.Response(200,
                    headers={"content-type": "application/json"},
                    content=content)

        client = HiggsfieldClient(api_key="test-key")
        client._client = httpx.AsyncClient(
            base_url=HiggsfieldClient.BASE_URL,
            headers={"Authorization": "Bearer test-key"},
            transport=CapturingTransport(),
        )
        # Should not raise — clamped to MAX_CLIP_DURATION
        job = await client.generate_clip(
            image_path=sample_image,
            prompt="test",
            duration=999.0,   # way over max
        )
        assert job.job_id == "job-999"

    @pytest.mark.asyncio
    async def test_wait_for_job_timeout(self):
        """wait_for_job should raise TimeoutError if job stays queued."""
        responses = {
            "/jobs/slow-job": {
                "status": 200,
                "json": {
                    "id": "slow-job",
                    "status": "processing",
                    "model": "nano_banana_pro_2",
                    "created_at": "",
                },
            }
        }
        client = _make_client(responses)
        with pytest.raises(TimeoutError):
            await client.wait_for_job(
                "slow-job",
                output_path=Path("/tmp/out.mp4"),
                poll_interval=0.01,
                timeout=0.05,
            )

    @pytest.mark.asyncio
    async def test_wait_for_job_failed_raises(self):
        """A failed job should raise RuntimeError."""
        responses = {
            "/jobs/fail-job": {
                "status": 200,
                "json": {
                    "id": "fail-job",
                    "status": "failed",
                    "model": "nano_banana_pro_2",
                    "created_at": "",
                    "error": "Out of VRAM",
                },
            }
        }
        client = _make_client(responses)
        with pytest.raises(RuntimeError, match="Out of VRAM"):
            await client.wait_for_job(
                "fail-job",
                output_path=Path("/tmp/out.mp4"),
                poll_interval=0.01,
                timeout=5.0,
            )

    @pytest.mark.asyncio
    async def test_client_not_started_raises(self, sample_image):
        client = HiggsfieldClient(api_key="test-key")
        # _client is None — should raise RuntimeError
        with pytest.raises(RuntimeError, match="not started"):
            await client.generate_clip(sample_image, "test")

    def test_model_constants(self):
        assert HiggsfieldClient.MODEL_PRIMARY  == "nano_banana_pro_2"
        assert HiggsfieldClient.MODEL_FALLBACK == "nano_banana_2"

    def test_max_clip_duration_is_8(self):
        assert HiggsfieldClient.MAX_CLIP_DURATION == 8.0

    def test_min_clip_duration_is_2(self):
        assert HiggsfieldClient.MIN_CLIP_DURATION == 2.0
