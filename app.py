import asyncio
import fcntl
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

import picker


app = FastAPI(title="Sports Odds ML Picker")
INDEX = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", response_class=FileResponse)
async def index():
    return FileResponse(INDEX, media_type="text/html")


@app.get("/api/health")
async def health():
    return {"status": "ok"}


def state_dir():
    return Path(os.getenv("SPORTS_PICKER_STATE_DIR") or Path(__file__).resolve().parent / "state")


def run_picker(target_odds, retrain):
    state = state_dir()
    state.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(target_odds=target_odds, retrain=retrain, no_sportybet=True)
    with (state / ".picker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return picker.run(args, state, datetime.now(timezone.utc))


@app.get("/api/pick")
async def pick(target_odds: float = 1.10, retrain: bool = False):
    headers = {"Cache-Control": "no-store"}
    if not math.isfinite(target_odds) or not 1.06 <= target_odds <= 10.00:
        return JSONResponse(
            {"error": "Target odds must be between 1.06 and 10.00."},
            status_code=400, headers=headers,
        )
    try:
        return JSONResponse(await asyncio.to_thread(run_picker, target_odds, retrain), headers=headers)
    except (OSError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=503, headers=headers)


@app.get("/api/history")
def history(check: bool = False):
    headers = {"Cache-Control": "no-store"}
    try:
        state = state_dir()
        if check and state.is_dir():
            with (state / ".picker.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                entries = picker.settle_history(state, datetime.now(timezone.utc))
        else:
            entries = picker.load_pick_history(state, datetime.now(timezone.utc))
        return JSONResponse({"history": picker.recent_history(entries),
                             "record": picker.summarize_history(entries)}, headers=headers)
    except (OSError, ValueError):
        return JSONResponse({"error": "Could not load pick history."}, status_code=503, headers=headers)
