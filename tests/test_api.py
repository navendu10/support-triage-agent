"""The FastAPI app via TestClient: real HTTP requests in memory, fakes for the model.

ticket_env (conftest.py) points the ticket functions at a temp SQLite file.
"""

import pytest
from fakes import TRACK
from fastapi.testclient import TestClient

from triage.api import app


@pytest.fixture
def client(ticket_env):
    return TestClient(app)


def submit(client, message="I want my money back"):
    response = client.post("/tickets", json={"message": message})
    assert response.status_code == 201
    return response.json()


def test_create_risky_ticket_is_pending(client):
    ticket = submit(client)
    assert ticket["status"] == "pending_review" and ticket["waiting_for_review"] is True
    assert ticket["risk_reasons"] == ["refund request"]


def test_create_safe_ticket_is_sent(client, ticket_env):
    ticket_env["model"].classification = TRACK
    assert submit(client, "Where is my parcel?")["status"] == "sent"


def test_get_ticket(client):
    tid = submit(client)["ticket_id"]
    response = client.get(f"/tickets/{tid}")
    assert response.status_code == 200 and response.json()["ticket_id"] == tid


def test_list_pending_only_shows_waiting_tickets(client, ticket_env):
    pending = submit(client)["ticket_id"]
    ticket_env["model"].classification = TRACK
    submit(client, "Where is my parcel?")
    response = client.get("/tickets", params={"status": "pending_review"})
    assert [t["ticket_id"] for t in response.json()] == [pending]
    assert len(client.get("/tickets").json()) == 2  # no filter: every ticket


@pytest.mark.parametrize("body, status, reply", [
    ({"action": "approve"}, "sent", "Your refund is on its way.\nShopNest Support"),
    ({"action": "edit", "text": "Refunded today."}, "edited_and_sent", "Refunded today."),
    ({"action": "reject"}, "rejected", "Your refund is on its way.\nShopNest Support"),
])
def test_review_actions(client, body, status, reply):
    tid = submit(client)["ticket_id"]
    response = client.post(f"/tickets/{tid}/review", json=body)
    assert response.status_code == 200
    assert response.json()["status"] == status and response.json()["reply"] == reply
    # Once reviewed, it no longer appears in the queue.
    assert client.get("/tickets", params={"status": "pending_review"}).json() == []


def test_unknown_ticket_is_404(client):
    assert client.get("/tickets/nope1234").status_code == 404
    response = client.post("/tickets/nope1234/review", json={"action": "approve"})
    assert response.status_code == 404
    assert "nope1234" in response.json()["detail"]


def test_reviewing_a_ticket_that_is_not_waiting_is_409(client):
    tid = submit(client)["ticket_id"]
    assert client.post(f"/tickets/{tid}/review", json={"action": "approve"}).status_code == 200
    response = client.post(f"/tickets/{tid}/review", json={"action": "approve"})  # again
    assert response.status_code == 409
    assert "not waiting for review" in response.json()["detail"]


@pytest.mark.parametrize("body", [
    {"action": "edit"},            # edit without text
    {"action": "maybe"},           # unknown action
    {},                            # missing action
])
def test_bad_review_body_is_422(client, body):
    tid = submit(client)["ticket_id"]
    assert client.post(f"/tickets/{tid}/review", json=body).status_code == 422


def test_empty_message_is_422_and_calls_no_model(client, ticket_env):
    assert client.post("/tickets", json={"message": ""}).status_code == 422
    assert ticket_env["model"].calls == 0


def test_review_makes_no_model_calls(client, ticket_env):
    tid = submit(client)["ticket_id"]
    calls_after_submit = ticket_env["model"].calls
    client.post(f"/tickets/{tid}/review", json={"action": "approve"})
    assert ticket_env["model"].calls == calls_after_submit == 2
