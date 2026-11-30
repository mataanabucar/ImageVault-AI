"""FastAPI app factory and production SPA hosting."""
from __future__ import annotations

from contextlib import asynccontextmanager, closing

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from ..config import PROJECT_ROOT, get_settings
from ..db.database import connect, init_db, transaction
from ..jobs.runner import get_runner, stop_runner
from ..safety import SafetyError
from ..scanner.rules import seed_rules
from .deps import origin_allowed
from .routes import ai, categories, duplicates, exclusions, exports, images, jobs, native, people, sources, system


@asynccontextmanager
async def _lifespan(app):
    settings = get_settings()
    settings.ensure_dirs()
    init_db(settings.db_path)
    with closing(connect(settings.db_path)) as conn, transaction(conn):
        # CREATE TABLE IF NOT EXISTS leaves these columns absent in older libraries.
        source_columns = {row["name"] for row in conn.execute("PRAGMA table_info(sources)")}
        for column in ("drive_letter", "volume_label"):
            if column not in source_columns:
                conn.execute(f"ALTER TABLE sources ADD COLUMN {column} TEXT")
        system.restore_settings(conn, settings)
        seed_rules(conn)
    runner = get_runner()
    try:
        yield
    finally:
        await run_in_threadpool(stop_runner, runner)


def create_app() -> FastAPI:
    app = FastAPI(title="ImageVault AI", version=system.VERSION, lifespan=_lifespan)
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

    for mod in (system, sources, jobs, images, exclusions, duplicates, exports, categories, ai, people, native):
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
            if candidate.is_file():
                return FileResponse(candidate)
            if path.startswith("assets/"):
                raise HTTPException(404, "Asset not found")
            return FileResponse(dist / "index.html")
    return app


app = create_app()
