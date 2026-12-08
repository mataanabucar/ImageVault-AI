"""FastAPI app factory and production SPA hosting."""
from __future__ import annotations

from asyncio import Condition
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from ..config import PROJECT_ROOT, get_settings
from ..jobs.runner import get_runner, stop_runner
from ..libraries import start as start_libraries
from ..safety import SafetyError, hold_app_instance
from .deps import origin_allowed
from .routes import (
    ai, archive, archives, backups, categories, duplicates, exclusions, exports, images, jobs, libraries,
    hierarchy, hybrid, learning, naming, native, organization, people, projects, review, saved_searches, sources, storage, system, workflow,
)


class LibraryRequestGate:
    """Keep in-flight API requests on one library during a switch or restore."""

    def __init__(self, app):
        self.app = app
        self.condition = Condition()
        self.readers = self.waiting = 0
        self.writer = False

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "").rstrip("/")
        if scope["type"] != "http" or not path.startswith("/api/"):
            await self.app(scope, receive, send)
            return
        writable = scope["method"] in {"POST", "PUT", "PATCH", "DELETE"}
        exclusive = writable and (
            path == "/api/libraries" or path.startswith("/api/libraries/")
            or (path.startswith("/api/backups/") and path.endswith("/restore"))
            or path in {"/api/system/reset", "/api/storage/clear"}
        )
        async with self.condition:
            if exclusive:
                self.waiting += 1
                try:
                    await self.condition.wait_for(lambda: not self.writer and not self.readers)
                    self.writer = True
                finally:
                    self.waiting -= 1
                    self.condition.notify_all()
            else:
                await self.condition.wait_for(lambda: not self.writer and not self.waiting)
                self.readers += 1
        try:
            await self.app(scope, receive, send)
        finally:
            async with self.condition:
                if exclusive:
                    self.writer = False
                else:
                    self.readers -= 1
                self.condition.notify_all()


def _recover_archives():
    """v0.4.0: reconcile unfinished managed-archive journals before any job or request can plan or sync.
    Never raises; unresolved archives are reported as 'conflicts' and refuse planning until resolved."""
    import logging
    from ..archive.managed import recover_all
    from ..db.database import connect
    settings = get_settings()
    try:
        conn = connect(settings.data_dir / "imagevault.db")
        try:
            for report in recover_all(conn, settings):
                if report.get("unresolved") or report.get("error"):
                    logging.getLogger(__name__).warning("Managed archive recovery: %s", report)
        finally:
            conn.close()
    except Exception:                                                     # noqa: BLE001
        logging.getLogger(__name__).exception("Managed archive recovery failed at startup")


from .. import events as _events
_events.on_library_switch(_recover_archives)   # the newly active library may have unfinished journals


@asynccontextmanager
async def _lifespan(app):
    settings = get_settings()
    with hold_app_instance(settings.app_dir):
        await run_in_threadpool(start_libraries, settings)
        await run_in_threadpool(_recover_archives)
        await run_in_threadpool(get_runner)
        try:
            yield
        finally:
            await run_in_threadpool(stop_runner)


def create_app() -> FastAPI:
    app = FastAPI(title="ImageVault AI", version=system.VERSION, lifespan=_lifespan)
    app.add_middleware(LibraryRequestGate)
    app.add_middleware(
        CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"], allow_headers=["*"],
    )

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        if request.client is None or request.client.host not in {"127.0.0.1", "::1"}:
            return JSONResponse(status_code=403, content={"detail": "Loopback clients only"})
        path = request.url.path
        if (path == "/api" or path.startswith("/api/")) and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            if not origin_allowed(request):
                return JSONResponse(status_code=403, content={"detail": "Origin is not allowed"})
        return await call_next(request)

    @app.exception_handler(SafetyError)
    async def safety_refusal(request: Request, exc: SafetyError):
        return JSONResponse(status_code=409, content={"detail": f"SAFETY: {exc}"})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        messages = [f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": "; ".join(messages)})

    for mod in (system, sources, jobs, images, exclusions, duplicates, exports, naming, categories, ai, people,
                native, libraries, backups, workflow, archive, archives, storage, saved_searches, organization,
                projects, review, hierarchy, learning, hybrid):
        app.include_router(mod.router, prefix="/api")

    dist = (PROJECT_ROOT / "frontend" / "dist").resolve()
    if (dist / "index.html").is_file():
        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path == "api" or path.startswith("api/"):
                raise HTTPException(404, "Not found")
            candidate = (dist / path).resolve()
            if not candidate.is_relative_to(dist):
                raise HTTPException(404, "Not found")
            # Hashed assets may be cached forever; the page itself must be re-checked so a rebuilt UI is
            # picked up on the next reload instead of a heuristically cached old page.
            if candidate.is_file():
                hashed = path.startswith("assets/")
                return FileResponse(candidate, headers={"Cache-Control": "public, max-age=31536000, immutable"
                                                        if hashed else "no-cache"})
            if path.startswith("assets/"):
                raise HTTPException(404, "Asset not found")
            return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
    return app


app = create_app()
