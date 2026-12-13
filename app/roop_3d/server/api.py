"""Production same-origin workstation serving with API-safe SPA fallback."""
from pathlib import Path
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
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
    # React UI 2.0 (app/roop_3d_ui_v2) is the default UI at "/"; React UI 1.0 is built with base /v1/ and served
    # there. 2.0 routes in the URL hash, so it needs no SPA fallback. Old /v2/ links redirect to "/". Routes are
    # registered before the "/" mount: a catch-all mount shadows anything added after it.
    v2_candidates = [root / "roop_3d_ui_v2/dist", root / "app/roop_3d_ui_v2/dist", Path(__file__).resolve().parents[2] / "roop_3d_ui_v2/dist"]
    v2 = next((c for c in v2_candidates if c.is_dir() and (c / "index.html").is_file()), None)
    ui = next((c for c in candidates if c.is_dir() and (c / "index.html").is_file()), None)
    if ui is not None:
        @app.get("/v1", include_in_schema=False)
        def ui_one():
            return RedirectResponse("/v1/", status_code=308)

        app.mount("/v1", WorkstationFiles(directory=str(ui), html=True), name="workstation_v1")
    if v2 is not None:
        def legacy_v2(path: str = ""):
            # lstrip: "/v2//host" must not become a protocol-relative redirect to another host.
            return RedirectResponse("/" + path.lstrip("/\\"), status_code=308)

        app.add_api_route("/v2", legacy_v2, include_in_schema=False)
        app.add_api_route("/v2/{path:path}", legacy_v2, include_in_schema=False)
        app.mount("/", WorkstationFiles(directory=str(v2), html=True), name="workstation")
    elif ui is not None:
        @app.get("/", include_in_schema=False)
        def default_ui():
            return RedirectResponse("/v1/", status_code=307)
    else:
        @app.get("/", response_class=HTMLResponse)
        def build_required():
            return '<!doctype html><html lang="en"><title>Roop 3D</title><h1>Roop 3D</h1><p>Build the workstation with npm ci and npx vite build in app/roop_3d_ui and app/roop_3d_ui_v2.</p><a href="/api/v1/health">Service health</a></html>'
