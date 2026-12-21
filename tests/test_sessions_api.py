"""Integration and unit tests for SessionManager, FastAPI REST API, WebSocket, and JSONL logs."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.config import Settings
from src.llm_agent import BaseLLMBackend, LLMAgent, MockBackend, PromptContext
from src.prompts import PROMPT_VERSION
from src.schemas import LLMBackendType
from src.server import create_app
from src.session_manager import SessionManager


class _SlowOrderedBackend(BaseLLMBackend):
    """Records concurrent overlap to verify per-session asyncio.Lock serialization."""

    def __init__(self, config: Settings, delay_s: float = 0.05) -> None:
        self._inner = MockBackend(config)
        self._delay_s = delay_s
        self.in_flight = 0
        self.max_in_flight = 0
        self.turn_order: list[int] = []

    async def generate_raw(self, context: PromptContext) -> str:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.turn_order.append(context.turn)
        try:
            await asyncio.sleep(self._delay_s)
            return await self._inner.generate_raw(context)
        finally:
            self.in_flight -= 1


def _make_config(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        llm_backend=LLMBackendType.MOCK,
        log_dir=str(tmp_path / "logs"),
        **overrides,
    )


def test_index_health_and_scenarios(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path))
    with TestClient(app) as client:
        idx = client.get("/")
        assert idx.status_code == 200
        assert "Adaptive Virtual Patient" in idx.text

        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["prompt_version"] == PROMPT_VERSION
        assert body["llm_backend"] == "mock"
        assert body["active_sessions"] == 0

        scenarios = client.get("/scenarios")
        assert scenarios.status_code == 200
        ids = {sc["scenario_id"] for sc in scenarios.json()["scenarios"]}
        assert ids == {"bad_news_diagnosis", "er_waiting_relative", "treatment_refusal"}


def test_rest_session_lifecycle_and_errors(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path))
    with TestClient(app) as client:
        bad = client.post("/sessions", json={"scenario_id": "does_not_exist"})
        assert bad.status_code == 400

        created = client.post("/sessions", json={"scenario_id": "bad_news_diagnosis"})
        assert created.status_code == 201
        info = created.json()
        sid = info["session_id"]
        assert info["prompt_version"] == PROMPT_VERSION

        empty = client.post(f"/sessions/{sid}/turn", json={"text": "   "})
        assert empty.status_code == 422

        turn1 = client.post(
            f"/sessions/{sid}/turn",
            json={"text": "Bonjour madame, je suis à votre écoute, prenez votre temps."},
        )
        assert turn1.status_code == 200
        t1_data = turn1.json()
        assert t1_data["turn"] == 1
        assert set(t1_data["latency_ms"]) == {"analyzer", "engine", "llm", "guardrails", "total"}

        history = client.get(f"/sessions/{sid}/history")
        assert history.status_code == 200
        assert len(history.json()["turns"]) == 1

        deleted = client.delete(f"/sessions/{sid}")
        assert deleted.status_code == 200
        assert client.get(f"/sessions/{sid}/history").status_code == 404
        assert client.delete(f"/sessions/{sid}").status_code == 404


def test_session_isolation_between_two_users(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path))
    with TestClient(app) as client:
        s1 = client.post("/sessions", json={"scenario_id": "er_waiting_relative"}).json()[
            "session_id"
        ]
        s2 = client.post("/sessions", json={"scenario_id": "er_waiting_relative"}).json()[
            "session_id"
        ]
        assert s1 != s2

        r1 = client.post(
            f"/sessions/{s1}/turn",
            json={"text": "Je comprends vraiment votre inquiétude, je suis là pour vous."},
        ).json()
        r2 = client.post(
            f"/sessions/{s2}/turn",
            json={"text": "Vous êtes idiot et insupportable, calmez-vous immédiatement !!"},
        ).json()

        assert r1["state"]["trust"] > r2["state"]["trust"]
        assert r1["state"]["agitation"] < r2["state"]["agitation"]
        assert r2["phase"] == "escalating"
        assert len(client.get(f"/sessions/{s1}/history").json()["turns"]) == 1
        assert len(client.get(f"/sessions/{s2}/history").json()["turns"]) == 1


@pytest.mark.asyncio
async def test_session_lock_serializes_concurrent_turns(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    slow_backend = _SlowOrderedBackend(cfg, delay_s=0.04)
    manager = SessionManager(cfg, llm_agent_factory=lambda c: LLMAgent(c, slow_backend))
    session = manager.create_session("bad_news_diagnosis")

    traces = await asyncio.gather(
        manager.process_turn(session.session_id, "Bonjour."),
        manager.process_turn(session.session_id, "Comment vous sentez-vous ?"),
        manager.process_turn(session.session_id, "Je suis là pour vous."),
    )

    assert slow_backend.max_in_flight == 1
    assert slow_backend.turn_order == [1, 2, 3]
    assert [t.turn_output.turn for t in traces] == [1, 2, 3]
    assert len(manager.get_history(session.session_id)) == 3


def test_max_sessions_returns_503(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, max_sessions=2)
    app = create_app(cfg)
    with TestClient(app) as client:
        assert (
            client.post("/sessions", json={"scenario_id": "bad_news_diagnosis"}).status_code == 201
        )
        assert (
            client.post("/sessions", json={"scenario_id": "treatment_refusal"}).status_code == 201
        )
        overflow = client.post("/sessions", json={"scenario_id": "er_waiting_relative"})
        assert overflow.status_code == 503


def test_ttl_cleanup_evicts_expired_sessions(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, session_ttl_min=1)
    manager = SessionManager(cfg)
    session = manager.create_session("bad_news_diagnosis")
    # Backdate last_activity past TTL (60s).
    session.last_activity = time.monotonic() - 120.0

    evicted = manager.cleanup_expired()
    assert evicted == 1
    assert len(manager.sessions) == 0


def test_websocket_protocol_and_jsonl_logging(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg)
    with TestClient(app) as client:
        # Missing session emits error frame.
        with client.websocket_connect("/ws/session/nonexistent-id") as ws_bad:
            err = ws_bad.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "session_not_found"

        sid = client.post("/sessions", json={"scenario_id": "treatment_refusal"}).json()[
            "session_id"
        ]
        with client.websocket_connect(f"/ws/session/{sid}") as ws:
            info = ws.receive_json()
            assert info["type"] == "session_info"
            assert info["session_id"] == sid
            assert info["turn"] == 0

            ws.send_json({"type": "user_message", "text": "", "client_ts": 123})
            empty_err = ws.receive_json()
            assert empty_err["type"] == "error"
            assert empty_err["code"] == "empty_message"

            ws.send_json({"type": "bogus"})
            unknown_err = ws.receive_json()
            assert unknown_err["type"] == "error"
            assert unknown_err["code"] == "unknown_message_type"

            ws.send_json(
                {
                    "type": "user_message",
                    "text": "Je suis désolé, mais dépêchez-vous de décider.",
                    "client_ts": 456,
                }
            )
            turn_msg = ws.receive_json()
            assert turn_msg["type"] == "agent_turn"
            assert turn_msg["turn"] == 1
            assert "non_verbal" in turn_msg
            assert "latency_ms" in turn_msg

            ws.send_json({"type": "reset"})
            reset_info = ws.receive_json()
            assert reset_info["type"] == "session_info"
            assert reset_info["turn"] == 0

    log_file = tmp_path / "logs" / f"{sid}.jsonl"
    assert log_file.exists()
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    entry = lines[0]
    assert entry["prompt_version"] == PROMPT_VERSION
    assert entry["config_hash"] == cfg.config_hash()
    assert entry["session_id"] == sid
    assert "raw_violations" in entry
    assert "guardrail_flags" in entry
    assert "raw_non_verbal" in entry
    assert "latency_ms" in entry
