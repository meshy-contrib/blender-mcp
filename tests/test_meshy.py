"""Meshy backend (utils/ai_mesh_backends.py): requests, polling, download - no network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from blender_mcp import __version__
from blender_mcp.utils import ai_mesh_backends as backends

KEY = "msy_test_key_not_real"
MODEL_URL = "https://assets.meshy.ai/tasks/task-1/model.glb?Expires=1&Signature=x"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("MESHY_API_KEY", KEY)
    monkeypatch.setattr(backends.tempfile, "gettempdir", lambda: str(tmp_path))


def _mock_http(monkeypatch, final: dict[str, Any]) -> list[httpx.Request]:
    seen: list[httpx.Request] = []
    states = [{"status": "IN_PROGRESS", "output": None}, final]

    def handler(r: httpx.Request) -> httpx.Response:
        seen.append(r)
        if r.method == "POST":
            return httpx.Response(202, json={"id": "task-1", "status": "PENDING"})
        if r.url.host == "assets.meshy.ai":
            return httpx.Response(200, content=b"glTF-bytes")
        return httpx.Response(200, json=states.pop(0))

    real = httpx.AsyncClient

    def client(*a: Any, **kw: Any) -> httpx.AsyncClient:
        kw["transport"] = httpx.MockTransport(handler)
        return real(*a, **kw)

    monkeypatch.setattr(backends.httpx, "AsyncClient", client)
    return seen


SUCCEEDED = {"status": "SUCCEEDED", "output": {"model_urls": {"glb": MODEL_URL}}}


async def test_text_to_3d_submits_polls_and_downloads(monkeypatch):
    seen = _mock_http(monkeypatch, SUCCEEDED)

    job = await backends.submit_generation(backend="meshy", prompt="a red chair", poll_interval=0)

    submit, first_poll, _, download = seen
    assert str(submit.url) == "https://api.meshy.ai/openapi/v2/text-to-3d"
    assert json.loads(submit.content) == {
        "ai_model": "latest",
        "texture_model": "meshy-7",
        "target_formats": ["glb"],
        "prompt": "a red chair",
    }
    assert str(first_poll.url) == "https://api.meshy.ai/openapi/v2/tasks/task-1"
    for request in (submit, first_poll, download):
        assert request.headers["User-Agent"] == f"blender-mcp/{__version__}"
    assert submit.headers["Authorization"] == f"Bearer {KEY}"
    assert "Authorization" not in download.headers
    assert Path(job.local_path).name == "meshy_task-1.glb"
    assert Path(job.local_path).read_bytes() == b"glTF-bytes"


async def test_image_to_3d_sends_data_uri_and_texture_prompt(monkeypatch, tmp_path):
    seen = _mock_http(monkeypatch, SUCCEEDED)
    image = tmp_path / "chair.JPG"
    image.write_bytes(b"abc")

    await backends.submit_generation(backend="meshy", prompt="oak", image_path=str(image), poll_interval=0)

    assert str(seen[0].url) == "https://api.meshy.ai/openapi/v2/image-to-3d"
    body = json.loads(seen[0].content)
    assert body["image_url"] == "data:image/jpeg;base64,YWJj"
    assert body["texture_prompt"] == "oak"
    assert "prompt" not in body


async def test_long_prompt_is_cut_to_the_api_limit(monkeypatch):
    seen = _mock_http(monkeypatch, SUCCEEDED)

    await backends.submit_generation(backend="meshy", prompt="x" * 900, poll_interval=0)

    assert len(json.loads(seen[0].content)["prompt"]) == 800


@pytest.mark.parametrize(
    ("final", "message"),
    [
        ({"status": "FAILED", "task_error": {"message": "moderation"}}, r"status=failed \(moderation\)"),
        ({"status": "CANCELED", "task_error": None}, "status=canceled"),
    ],
)
async def test_terminal_failure_stops_polling(monkeypatch, final, message):
    _mock_http(monkeypatch, final)

    with pytest.raises(RuntimeError, match=message):
        await backends.submit_generation(backend="meshy", prompt="a chair", poll_interval=0)


async def test_api_error_keeps_status_and_body(monkeypatch):
    real = httpx.AsyncClient
    transport = httpx.MockTransport(lambda r: httpx.Response(402, json={"message": "Insufficient funds"}))
    monkeypatch.setattr(backends.httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw))

    with pytest.raises(RuntimeError, match=r"Meshy API error 402.*Insufficient funds"):
        await backends.submit_generation(backend="meshy", prompt="a chair")


async def test_unsupported_image_type_is_rejected(tmp_path):
    image = tmp_path / "chair.gif"
    image.write_bytes(b"GIF89a")

    with pytest.raises(ValueError, match="JPG, PNG or WebP"):
        await backends.submit_generation(backend="meshy", prompt="", image_path=str(image))


async def test_missing_key_names_the_env_var(monkeypatch):
    monkeypatch.delenv("MESHY_API_KEY")

    with pytest.raises(ValueError, match="MESHY_API_KEY"):
        await backends.submit_generation(backend="meshy", prompt="a chair")
