from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ponglab.session import AtariSession, GAME_TITLE


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"

app = FastAPI(title=f"{GAME_TITLE} Gymnasium Lab")

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    session = AtariSession()
    send_lock = asyncio.Lock()

    async def send_state(extra: dict[str, Any] | None = None, include_frame: bool = True) -> None:
        payload: dict[str, Any] = {
            "type": "state",
            "snapshot": session.snapshot(),
            "frame": session.render_frame_data_url() if include_frame else None,
        }
        if extra:
            payload.update(extra)
        async with send_lock:
            await websocket.send_json(payload)

    async def runner() -> None:
        while True:
            if session.running:
                session.tick()
                await send_state()
                await asyncio.sleep(1 / session.config.game_speed)
            else:
                await asyncio.sleep(0.1)

    async def receiver() -> None:
        await send_state(include_frame=False)
        while True:
            message = await websocket.receive_json()
            extra = handle_command(session, message)
            await send_state(extra=extra)

    runner_task = asyncio.create_task(runner())
    try:
        await receiver()
    except WebSocketDisconnect:
        pass
    finally:
        runner_task.cancel()
        session.close()


def handle_command(session: AtariSession, message: dict[str, Any]) -> dict[str, Any] | None:
    command = message.get("type")
    if command == "configure":
        session.configure(
            mode=message.get("mode"),
            run_mode=message.get("run_mode"),
            step_limit=message.get("step_limit"),
            episode_limit=message.get("episode_limit"),
            test_episodes=message.get("test_episodes"),
            seed=message.get("seed"),
            target_fps=message.get("target_fps"),
            game_speed=message.get("game_speed"),
            train_keyboard_takeover=message.get("train_keyboard_takeover"),
        )
    elif command == "start_reset":
        session.start_or_reset(seed=message.get("seed"))
    elif command == "start":
        session.start()
    elif command == "pause":
        session.pause()
    elif command == "reset":
        session.reset(seed=message.get("seed"))
    elif command == "step":
        session.step(int(message.get("action", session.human_action)))
    elif command == "action":
        session.set_human_action(int(message.get("action", 0)))
    elif command == "single_trial":
        result = session.run_single_trial(seed=message.get("seed"))
        return {"type": "test_result", "result": result}
    elif command == "test_plan":
        result = session.run_test_plan()
        return {"type": "test_result", "result": result}
    else:
        return {"type": "error", "message": f"Unknown command: {command}"}
    return None


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
