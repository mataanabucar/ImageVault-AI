"""FastAPI app factory. OWNER: WS-A (core backend); lead pre-wired routers."""
from __future__ import annotations

from fastapi import FastAPI

from ..config import get_settings
from ..db.database import init_db
from .routes import ai, categories, duplicates, exclusions, exports, images, jobs, people, sources, system


def create_app() -> FastAPI:
    settings = get_settings()
    settings.ensure_dirs()
    init_db(settings.db_path)
    app = FastAPI(title="ImageVault AI", version="0.1.0")
    for mod in (system, sources, jobs, images, exclusions, duplicates, exports, categories, ai, people):
        app.include_router(mod.router, prefix="/api")
    return app


app = create_app()
