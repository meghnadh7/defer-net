"""Tests for FastAPI prediction endpoint."""

import pytest
import io
from PIL import Image
from unittest.mock import patch, MagicMock
import numpy as np
import torch


def make_test_image_bytes() -> bytes:
    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_health_endpoint():
    """Smoke test that the health route exists and returns 200 when model is loaded."""
    from fastapi.testclient import TestClient
    from api.server import app

    with patch("api.server.model", MagicMock()), \
         patch("api.server.device", torch.device("cpu")), \
         patch("api.server.cfg", {}):
        client = TestClient(app)
        # Health check should work even with mocked globals
        resp = client.get("/health")
        assert resp.status_code == 200
