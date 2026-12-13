"""Production same-origin workstation serving with API-safe SPA fallback."""
from pathlib import Path
from fastapi.responses import FileResponse, HTMLResponse
from starlette.exceptions import HTTPException
from starlette.staticfiles import StaticFiles
from roop_3d.audit.isolation import safe_path
from fastapi import APIRouter, Request
from typing import Literal
from roop_3d.core.settings import Contract
from roop_3d.core.errors import DomainError

benchmark_router = APIRouter(prefix="/api/v1/settings")


class ThreadBenchmarkRequest(Contract):
    profile: Literal["quick", "full"] = "quick"


@benchmark_router.post("/benchmark_threads", status_code=202)
def benchmark_threads(value: ThreadBenchmarkRequest, request: Request):
    from roop_3d.jobs.schema import JobState
    if any(job.state in (JobState.preparing, JobState.running) for job in request.app.state.jobs.list()):
        raise DomainError("BENCHMARK_BUSY", "Wait for active jobs before benchmarking GPU concurrency", 409)
    try:
        return request.app.state.thread_benchmark.start(value.profile)
    except RuntimeError:
        raise DomainError("BENCHMARK_BUSY", "A thread benchmark is already running", 409) from None


@benchmark_router.get("/benchmark_status")
def benchmark_status(request: Request):
    return request.app.state.thread_benchmark.snapshot()


class WorkstationFiles(StaticFiles):
    async def get_response(self, path, scope):
        portable = path.replace("\\", "/").lstrip("/")
        if portable == "api" or portable.startswith("api/") or portable == "openapi.json":
            raise HTTPException(404)
        try:
            response = await super().get_response(path, scope)
        except HTTPException as error:
            ui_route = portable.split("/", 1)[0] in {"projects", "workstation"}
            if error.status_code != 404 or Path(path).suffix or not ui_route:
                raise
            response = await super().get_response("index.html", scope)
        # Hashed files under assets/ are immutable; the HTML entry point must be revalidated
        # or a browser keeps loading the previous build after an update.
        if not portable.startswith("assets/"):
            response.headers["Cache-Control"] = "no-cache"
        return response


def mount_workstation(app, root: Path) -> None:
    candidates = [
        root / "roop_3d_ui/dist",
        root / "app/roop_3d_ui/dist",
        root / "react-ui/dist",
        root / "app/react-ui/dist",
        Path(__file__).resolve().parents[2] / "roop_3d_ui/dist",
    ]
    # React UI 2.0 (app/roop_3d_ui_v2) is served beside 1.0 at /v2/. It routes in the URL hash, so the
    # static files need no SPA fallback; it is mounted first so the 1.0 catch-all at / never shadows it.
    v2_candidates = [root / "roop_3d_ui_v2/dist", root / "app/roop_3d_ui_v2/dist", Path(__file__).resolve().parents[2] / "roop_3d_ui_v2/dist"]
    v2 = next((c for c in v2_candidates if c.is_dir() and (c / "index.html").is_file()), None)
    if v2 is not None:
        app.mount("/v2", WorkstationFiles(directory=str(v2), html=True), name="workstation_v2")
    ui = next((c for c in candidates if c.is_dir() and (c / "index.html").is_file()), None)
    if ui is not None:
        app.mount("/", WorkstationFiles(directory=str(ui), html=True), name="workstation")
    else:
        @app.get("/", response_class=HTMLResponse)
        def build_required():
            return '<!doctype html><html lang="en"><title>Roop 3D</title><h1>Roop 3D</h1><p>Build the workstation with npm ci and npm run build in app/roop_3d_ui.</p><a href="/api/v1/health">Service health</a></html>'
