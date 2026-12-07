"""FastAPI app: JSON API + single-page UI for psearch."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import (
    Config,
    ConfigError,
    MissingCredentialError,
    add_exclusion,
    default_config_path,
    get_api_key,
    load_config,
)
from ..history import DomainCache, load_cache, remove_domain_from_cache, sync_history
from ..pipeline import run_search, shared_reranker
from ..retrieval import RetrievalClient, RetrievalError

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
_MODES = ("fast", "turbo", "basic")


class ExcludeBody(BaseModel):
    domain: str = Field(..., min_length=1, max_length=253)


class AppState:
    """Everything the routes need, built once in the lifespan hook."""

    def __init__(self, config: Config, config_path: Path, cache_path: Optional[Path]) -> None:
        self.config = config
        self.config_path = config_path
        self.cache_path = cache_path
        self.cache: Optional[DomainCache] = None
        self.client: Optional[RetrievalClient] = None
        self.reranker_name = "disabled"
        self.config_error: Optional[str] = None
        self.last_query: Optional[dict] = None

    def refresh_cache(self) -> Optional[DomainCache]:
        self.cache = load_cache(self.cache_path)
        return self.cache

    def reload_config(self) -> None:
        """Re-read config.yaml so hand edits apply without a restart.

        Without this, ``POST /api/sync`` would happily rewrite the domain cache
        using the exclusion list captured at startup, silently undoing any
        ``exclude_domains`` change made while the server was running.
        """
        self.config = load_config(self.config_path)

    @property
    def domains(self) -> list:
        return self.cache.domains if self.cache else []


def create_app(
    config_path: str | Path | None = None,
    cache_path: str | Path | None = None,
) -> FastAPI:
    resolved_config = Path(config_path).expanduser() if config_path else default_config_path()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = AppState(load_config(resolved_config), resolved_config, Path(cache_path) if cache_path else None)
        app.state.ps = state

        state.refresh_cache()

        key = get_api_key(required=False)
        if key:
            state.client = RetrievalClient(
                key,
                base_url=state.config.retrieval.base_url,
                timeout_s=state.config.retrieval.timeout_s,
                max_retries=state.config.retrieval.max_retries,
            )
        else:
            logger.warning("PARALLEL_API_KEY is not set — /api/search will return a 400")

        if state.config.rerank.enabled:
            reranker = shared_reranker(state.config)
            state.reranker_name = await asyncio.to_thread(reranker.warm)
        else:
            state.reranker_name = "disabled"

        try:
            yield
        finally:
            if state.client is not None:
                await state.client.aclose()

    app = FastAPI(
        title="psearch",
        description="Search only the sites you actually visit.",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def state_of(request: Request) -> AppState:
        return request.app.state.ps

    # ----------------------------------------------------------------- UI ---
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        page = STATIC_DIR / "index.html"
        if not page.is_file():
            raise HTTPException(status_code=500, detail="index.html is missing")
        return FileResponse(
            page,
            media_type="text/html",
            headers={"cache-control": "no-store"},
        )

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        icon = STATIC_DIR / "favicon.svg"
        if icon.is_file():
            return FileResponse(icon, media_type="image/svg+xml")
        return Response(status_code=204)

    # ---------------------------------------------------------------- API ---
    @app.get("/api/domains")
    async def api_domains(request: Request) -> dict[str, Any]:
        state = state_of(request)
        cache = state.cache or state.refresh_cache()
        domains = [d.as_dict() for d in (cache.domains if cache else [])]
        return {
            "domains": domains,
            "count": len(domains),
            "last_sync": cache.generated_at if cache else None,
            "browser": cache.browser if cache else None,
            "sources": cache.sources if cache else [],
            "total_urls": cache.total_urls if cache else 0,
            "reranker": state.reranker_name,
            "model": state.config.rerank.model,
            "api_key": bool(state.client),
        }

    @app.get("/api/search")
    async def api_search(
        request: Request,
        q: str = Query(..., min_length=1, max_length=500),
        top: Optional[int] = Query(None, ge=1, le=50),
        mode: Optional[str] = Query(None),
        split: Optional[bool] = Query(None),
        rerank: Optional[bool] = Query(None),
    ) -> JSONResponse:
        state = state_of(request)
        if mode is not None and mode not in _MODES:
            raise HTTPException(status_code=400, detail=f"mode must be one of {', '.join(_MODES)}")

        domains = state.domains
        if not domains:
            return JSONResponse(
                status_code=409,
                content={
                    "code": "no_domains",
                    "detail": "No domains indexed yet. Sync your browser history first.",
                },
            )
        if state.client is None:
            return JSONResponse(
                status_code=400,
                content={
                    "code": "missing_key",
                    "detail": "PARALLEL_API_KEY is not set. Add it to .env and restart.",
                },
            )

        try:
            response = await run_search(
                q,
                domains=domains,
                config=state.config,
                top_k=top,
                mode=mode,
                split=split,
                rerank=rerank,
                client=state.client,
            )
        except RetrievalError as exc:
            return JSONResponse(status_code=502, content={"code": "retrieval_failed", "detail": str(exc)})
        except MissingCredentialError as exc:
            return JSONResponse(status_code=400, content={"code": "missing_key", "detail": str(exc)})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        payload = response.as_dict()
        state.last_query = payload
        return JSONResponse(payload)

    @app.post("/api/sync")
    async def api_sync(request: Request) -> dict[str, Any]:
        state = state_of(request)
        body: dict[str, Any] = {}
        if request.headers.get("content-type", "").startswith("application/json"):
            try:
                parsed = await request.json()
                if isinstance(parsed, dict):
                    body = parsed
            except ValueError:
                body = {}

        try:
            state.reload_config()
        except ConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        browser = str(body.get("browser") or state.config.history.browser)
        limit = int(body.get("limit") or state.config.history.limit)
        try:
            cache = await asyncio.to_thread(
                sync_history,
                browser=browser,
                db_path=state.config.history.db_path,
                limit=limit,
                exclude_domains=state.config.exclude_domains,
                cache_path=state.cache_path,
            )
        except FileNotFoundError as exc:
            return JSONResponse(status_code=404, content={"code": "no_history", "detail": str(exc)})
        except OSError as exc:
            return JSONResponse(status_code=500, content={"code": "sync_failed", "detail": str(exc)})

        state.cache = cache
        return {
            "count": len(cache.domains),
            "last_sync": cache.generated_at,
            "total_urls": cache.total_urls,
            "sources": cache.sources,
        }

    @app.post("/api/domains/exclude")
    async def api_exclude(request: Request, payload: ExcludeBody) -> dict[str, Any]:
        state = state_of(request)
        try:
            changed, path, exclusions = add_exclusion(payload.domain, state.config_path)
        except ConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        state.config.exclude_domains = exclusions
        updated = remove_domain_from_cache(payload.domain, state.cache_path, cache=state.cache)
        if updated is not None:
            state.cache = updated

        return {
            "changed": changed,
            "config_path": str(path),
            "excluded": payload.domain,
            "count": len(state.domains),
            "domains": [d.as_dict() for d in state.domains],
            "last_sync": state.cache.generated_at if state.cache else None,
        }

    return app


app = create_app()
