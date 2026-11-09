import pytest
from fastapi.testclient import TestClient

from app.main import create_app


def test_live() -> None:
    with TestClient(create_app()) as client:
        resp = client.get("/health/live")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.integration
def test_ready_with_dependencies() -> None:
    with TestClient(create_app()) as client:
        resp = client.get("/health/ready")
    body = resp.json()
    assert resp.status_code == 200, body
    assert body["db"] is True
    assert body["redis"] is True
