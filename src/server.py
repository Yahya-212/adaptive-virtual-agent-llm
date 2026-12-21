"""FastAPI REST + WebSocket server for the adaptive virtual patient agent."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.config import Settings
from src.prompts import PROMPT_VERSION
from src.scenarios import SCENARIOS
from src.schemas import AgentTurnOutput, LearnerAffect
from src.session_manager import (
    MaxSessionsReachedError,
    SessionManager,
    SessionNotFoundError,
    UnknownScenarioError,
)
from src.vision_analyzer import BaseVisionAnalyzer, create_vision_analyzer

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_PATH = REPO_ROOT / "frontend" / "index.html"


class CreateSessionRequest(BaseModel):
    """Body payload for ``POST /sessions``."""

    scenario_id: str = Field(min_length=1)


class TurnRequest(BaseModel):
    """Body payload for ``POST /sessions/{session_id}/turn``."""

    text: str = Field(min_length=1)


def create_app(
    config: Settings | None = None,
    session_manager: SessionManager | None = None,
    vision_analyzer: BaseVisionAnalyzer | None = None,
) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    cfg = config or Settings()
    manager = session_manager or SessionManager(cfg)
    vision = vision_analyzer or create_vision_analyzer(cfg)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        manager.start_cleanup_loop()
        try:
            yield
        finally:
            await manager.stop_cleanup_loop()

    app = FastAPI(
        title="Adaptive Virtual Agent LLM",
        version="0.2.0",
        description=(
            "Real-time embodied adaptive virtual patient agent with explicit affective "
            "state engine, structured memory, and two-layer guardrails."
        ),
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.session_manager = manager
    app.state.vision_analyzer = vision

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        if not FRONTEND_PATH.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Frontend index.html not found.",
            )
        return FileResponse(FRONTEND_PATH)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        manager.cleanup_expired()
        return {
            "status": "ok",
            "llm_backend": cfg.llm_backend.value,
            "model_name": cfg.model_name,
            "ablation_mode": cfg.ablation_mode.value,
            "prompt_version": PROMPT_VERSION,
            "config_hash": cfg.config_hash(),
            "active_sessions": len(manager.sessions),
            "max_sessions": cfg.max_sessions,
        }

    @app.get("/scenarios")
    async def list_scenarios() -> dict[str, Any]:
        items = [
            {
                "scenario_id": sc.scenario_id,
                "title": sc.title,
                "agent_name": sc.agent_name,
                "agent_role": sc.agent_role,
                "learner_role": sc.learner_role,
                "persona_description": sc.persona_description,
                "initial_state": sc.initial_state.model_dump(mode="json"),
                "disclaimer": sc.disclaimer,
            }
            for sc in SCENARIOS.values()
        ]
        return {"scenarios": items}

    @app.post("/sessions", status_code=status.HTTP_201_CREATED)
    async def create_session(body: CreateSessionRequest) -> dict[str, Any]:
        try:
            session = manager.create_session(body.scenario_id)
        except UnknownScenarioError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except MaxSessionsReachedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        return manager.session_info_payload(session)

    @app.post("/sessions/{session_id}/turn", response_model=AgentTurnOutput)
    async def post_turn(session_id: str, body: TurnRequest) -> AgentTurnOutput:
        text = body.text.strip()
        if not text:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Turn text must not be empty.",
            )
        try:
            trace = await manager.process_turn(session_id, text)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return trace.turn_output

    @app.get("/sessions/{session_id}/history")
    async def get_history(session_id: str) -> dict[str, Any]:
        try:
            session = manager.get_session(session_id)
            turns = manager.get_history(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return {
            "session_id": session_id,
            "scenario_id": session.scenario_id,
            "turns": [t.model_dump(mode="json") for t in turns],
        }

    @app.delete("/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, str]:
        try:
            manager.delete_session(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return {"status": "deleted", "session_id": session_id}

    @app.websocket("/ws/session/{session_id}")
    async def websocket_session(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        try:
            session = manager.get_session(session_id)
        except SessionNotFoundError as exc:
            await websocket.send_json(
                {"type": "error", "code": "session_not_found", "message": str(exc)}
            )
            await websocket.close(code=4404)
            return

        await websocket.send_json({"type": "session_info", **manager.session_info_payload(session)})

        try:
            while True:
                raw_message = await websocket.receive_text()
                try:
                    data = json.loads(raw_message)
                except json.JSONDecodeError:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "invalid_json",
                            "message": "Incoming message must be valid JSON.",
                        }
                    )
                    continue

                if not isinstance(data, dict):
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "invalid_payload",
                            "message": "Message payload must be a JSON object.",
                        }
                    )
                    continue

                msg_type = data.get("type")
                if msg_type == "user_message":
                    text = str(data.get("text", "")).strip()
                    if not text:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "code": "empty_message",
                                "message": "Field 'text' must not be empty.",
                            }
                        )
                        continue
                    explicit_affect: LearnerAffect | None = None
                    if isinstance(data.get("learner_affect"), dict):
                        try:
                            explicit_affect = LearnerAffect.model_validate(data["learner_affect"])
                        except Exception:  # noqa: BLE001
                            explicit_affect = None
                    try:
                        trace = await manager.process_turn(
                            session_id,
                            text,
                            learner_affect=explicit_affect,
                        )
                    except SessionNotFoundError as exc:
                        await websocket.send_json(
                            {"type": "error", "code": "session_not_found", "message": str(exc)}
                        )
                        await websocket.close(code=4404)
                        return
                    await websocket.send_json(
                        {"type": "agent_turn", **trace.turn_output.model_dump(mode="json")}
                    )
                elif msg_type == "video_frame":
                    image_b64 = str(data.get("image_b64", ""))
                    if not image_b64:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "code": "empty_frame",
                                "message": "Field 'image_b64' must not be empty.",
                            }
                        )
                        continue
                    affect = await asyncio.to_thread(vision.analyze_base64, image_b64)
                    # Discard reference to raw frame string immediately; zero persistence.
                    del image_b64
                    try:
                        manager.update_learner_affect(session_id, affect)
                    except SessionNotFoundError as exc:
                        await websocket.send_json(
                            {"type": "error", "code": "session_not_found", "message": str(exc)}
                        )
                        await websocket.close(code=4404)
                        return
                    await websocket.send_json(
                        {"type": "learner_affect", **affect.model_dump(mode="json")}
                    )
                elif msg_type == "reset":
                    try:
                        reset_sess = await manager.reset_session(session_id)
                    except SessionNotFoundError as exc:
                        await websocket.send_json(
                            {"type": "error", "code": "session_not_found", "message": str(exc)}
                        )
                        await websocket.close(code=4404)
                        return
                    await websocket.send_json(
                        {"type": "session_info", **manager.session_info_payload(reset_sess)}
                    )
                else:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "code": "unknown_message_type",
                            "message": f"Unsupported message type: {msg_type!r}.",
                        }
                    )
        except WebSocketDisconnect:
            return

    return app


app = create_app()
