#!/usr/bin/env python3
import json
import uuid
import asyncio
from pathlib import Path
from typing import Dict, List, Optional, Any

import httpx
from fastapi import FastAPI, Request, HTTPException, Body
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
import logging


logger = logging.getLogger("proxy_gpt")
logger.setLevel(logging.INFO)


# -------------------------------------------------
# Config
# -------------------------------------------------

CONFIG_PATH = Path("/var/www/config/proxy_gpt.conf")

app = FastAPI(title="Local GPT Proxy")

# -------------------------------------------------
# Data models
# -------------------------------------------------
class ServerConfig(BaseModel):
        id: str
        host: str
        port: int
        models: List[str] = Field(default_factory=list)
        enabled: bool = True

        @property
        def base_url(self) -> str:
                return f"http://{self.host}:{self.port}"


class AddServerRequest(BaseModel):
        host: str
        port: int
        models: List[str]
        id: Optional[str] = None
        enabled: Optional[bool] = True


class PingResult(BaseModel):
        id: str
        host: str
        port: int
        ok: bool
        error: Optional[str] = None

class RefreshModelsResult(BaseModel):
        server_id: str
        host: str
        port: int
        ok: bool
        models: List[str] = Field(default_factory=list)
        error: Optional[str] = None

# -------------------------------------------------
# In-memory state + config helpers
# -------------------------------------------------

servers: Dict[str, ServerConfig] = {}
# For simple round-robin per model
model_rr_counters: Dict[str, int] = {}


def load_config() -> None:
        global servers
        if not CONFIG_PATH.exists():
                servers = {}
                return
        try:
                data = json.loads(CONFIG_PATH.read_text())
                servers_list = data.get("servers", [])
                servers = {s["id"]: ServerConfig(**s) for s in servers_list}
        except Exception as e:
                print(f"Failed to load config: {e}")
                servers = {}


def save_config() -> None:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {
                "servers": [s.dict() for s in servers.values()]
        }
        tmp_path = CONFIG_PATH.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, indent=2))
        tmp_path.replace(CONFIG_PATH)


def get_servers_for_model(model: str) -> List[ServerConfig]:
        return [
                s for s in servers.values()
                if s.enabled and model in s.models
        ]


def select_server_for_model(model: str) -> ServerConfig:
        candidates = get_servers_for_model(model)
        if not candidates:
                raise HTTPException(
                        status_code=502,
                        detail=f"No servers registered for model '{model}'."
                )
        # Round-robin by model
        idx = model_rr_counters.get(model, 0)
        chosen = candidates[idx % len(candidates)]
        model_rr_counters[model] = idx + 1
        return chosen

# -------------------------------------------------
# Startup
# -------------------------------------------------

@app.on_event("startup")
async def startup_event():
        load_config()
        print(f"Loaded {len(servers)} servers from config.")


# -------------------------------------------------
# Management Endpoints
# -------------------------------------------------


@app.get("/ping")
async def ping():
        return "pong"

@app.get("/ping_servers")
async def ping_server(server_id: Optional[str] = None):
        """
        Ping each server by calling /v1/models (OpenAI-style health check).
        If server_id is provided, only ping that one.
        """
        targets: List[ServerConfig]

        if server_id:
                s = servers.get(server_id)
                if not s:
                        raise HTTPException(status_code=404, detail="Server not found")
                targets = [s]
        else:
                targets = list(servers.values())

        results: List[PingResult] = []

        async def check(s: ServerConfig):
                url = f"{s.base_url}/v1/models"
                try:
                        async with httpx.AsyncClient(timeout=3.0) as client:
                                r = await client.get(url)
                        ok = r.status_code < 500
                        err = None if ok else f"HTTP {r.status_code}"
                except Exception as e:
                        ok = False
                        err = str(e)
                results.append(
                        PingResult(
                                id=s.id,
                                host=s.host,
                                port=s.port,
                                ok=ok,
                                error=err,
                        )
                )

        await asyncio.gather(*(check(s) for s in targets))
        return {"results": [r.dict() for r in results]}


@app.post("/add_server")
async def add_server(req: AddServerRequest):
        """
        Register or update a server.
        """
        # Use provided ID or generate a new one
        sid = req.id or str(uuid.uuid4())

        servers[sid] = ServerConfig(
                id=sid,
                host=req.host,
                port=req.port,
                models=req.models,
                enabled=req.enabled if req.enabled is not None else True,
        )
        save_config()
        return {"status": "ok", "server": servers[sid]}


@app.get("/servers")
async def list_servers():
        return {"servers": list(servers.values())}


@app.delete("/servers/{server_id}")
async def remove_server(server_id: str):
        if server_id not in servers:
                raise HTTPException(status_code=404, detail="Server not found")
        removed = servers.pop(server_id)
        save_config()
        return {"status": "ok", "removed": removed}

@app.post("/refresh_models")
async def refresh_models():
        """
        Auto-detect available models from each upstream server by calling /v1/models.

        - Updates servers[sid].models
        - Persists to CONFIG_PATH
        - Returns a per-server summary
        """
        results: List[RefreshModelsResult] = []

        timeout = httpx.Timeout(
                connect=5.0,
                read=15.0,   # /v1/models should be fast; no need for huge timeout
                write=5.0,
                pool=5.0,
        )

        async def refresh_server(s: ServerConfig):
                url = f"{s.base_url}/v1/models"
                try:
                        async with httpx.AsyncClient(timeout=timeout) as client:
                                r = await client.get(url)
                        if r.status_code >= 400:
                                err = f"HTTP {r.status_code}: {r.text[:200]}"
                                logger.warning(f"[refresh_models] {s.id} error: {err}")
                                results.append(
                                        RefreshModelsResult(
                                                server_id=s.id,
                                                host=s.host,
                                                port=s.port,
                                                ok=False,
                                                error=err,
                                        )
                                )
                                return

                        payload = r.json()

                        # Expect OpenAI-style: { "data": [ { "id": "model-name", ... }, ... ] }
                        data = payload.get("data")
                        if not isinstance(data, list):
                                err = "Unexpected /v1/models format (no 'data' list)"
                                logger.warning(f"[refresh_models] {s.id} error: {err}")
                                results.append(
                                        RefreshModelsResult(
                                                server_id=s.id,
                                                host=s.host,
                                                port=s.port,
                                                ok=False,
                                                error=err,
                                        )
                                )
                                return

                        models: List[str] = []
                        for item in data:
                                mid = item.get("id")
                                if isinstance(mid, str):
                                        models.append(mid)

                        # Update server config in-memory
                        s.models = sorted(set(models))

                        results.append(
                                RefreshModelsResult(
                                        server_id=s.id,
                                        host=s.host,
                                        port=s.port,
                                        ok=True,
                                        models=s.models,
                                )
                        )

                except Exception as e:
                        err = str(e)
                        logger.exception(f"[refresh_models] Error talking to {url}")
                        results.append(
                                RefreshModelsResult(
                                        server_id=s.id,
                                        host=s.host,
                                        port=s.port,
                                        ok=False,
                                        error=err,
                                )
                        )

        # Only refresh enabled servers
        tasks = [refresh_server(s) for s in servers.values() if s.enabled]
        if tasks:
                await asyncio.gather(*tasks)

        # Persist updated models to disk
        save_config()

        return {
                "status": "ok",
                "servers": [r.dict() for r in results],
        }

@app.get("/models")
async def list_models():
        all_models = set()

        for s in servers.values():
                if s.enabled:
                        for m in s.models:
                                all_models.add(m)

        return {"models": sorted(all_models)}

@app.get("/v1/models")
async def openai_style_models():
        items = []

        for s in servers.values():
                if not s.enabled:
                        continue

                for m in s.models:
                        items.append({
                                "id": m,
                                "object": "model",
                                "owned_by": s.id,
                                "server": {
                                        "host": s.host,
                                        "port": s.port
                                }
                        })

        return {"object": "list", "data": items}

# -------------------------------------------------
# Proxy for /v1/*
# -------------------------------------------------

async def extract_model_from_body(request: Request) -> str:
        """
        Read JSON body once, extract 'model', and return body bytes + model.
        """
        body_bytes = await request.body()
        if not body_bytes:
                raise HTTPException(status_code=400, detail="Missing request body")

        try:
                data = json.loads(body_bytes)
        except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Body must be JSON")

        model = data.get("model")
        if not model or not isinstance(model, str):
                raise HTTPException(
                        status_code=400,
                        detail="Request JSON must include a string 'model' field"
                )

        return model, body_bytes, data


@app.api_route("/v1/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def proxy_v1(full_path: str, request: Request):
        """
        Generic proxy for /v1/**

        - For POST/PUT/PATCH we look at the JSON body to get 'model'
        - Choose a server that supports that model
        - Forward the request and return the response
        """
        method = request.method.upper()

        # Extract JSON body + model if needed
        body_bytes: Optional[bytes] = None
        model: Optional[str] = None
        json_data: Optional[Dict[str, Any]] = None
        stream_flag: bool = False

        if method in {"POST", "PUT", "PATCH"}:
                model, body_bytes, json_data = await extract_model_from_body(request)
                stream_flag = bool(json_data.get("stream"))  # OpenAI-style streaming flag
                target_server = select_server_for_model(model)
        else:
                # For GET/DELETE etc, optionally accept ?model=
                query_params = dict(request.query_params)
                model = query_params.get("model")
                if not model:
                        raise HTTPException(
                                status_code=400,
                                detail="Query parameter 'model' is required for non-body methods"
                        )
                target_server = select_server_for_model(model)

        target_url = f"{target_server.base_url}/v1/{full_path}"

        # Build headers (drop host)
        headers = dict(request.headers)
        headers.pop("host", None)

        # Query string
        query_string = request.url.query
        url_with_query = target_url + (f"?{query_string}" if query_string else "")


        # --------------- STREAMING PATH ---------------
        # Only make sense for POST/PUT/PATCH with JSON and stream=true
        if stream_flag and method in {"POST", "PUT", "PATCH"}:
                # For streaming we don't bother preserving all upstream headers,
                # we just behave like OpenAI: text/event-stream with chunked transfer.
                async def event_stream():
                        timeout = httpx.Timeout(
                                connect=10.0,
                                read=None,   # allow long-lived stream
                                write=10.0,
                                pool=10.0,
                        )
                        async with httpx.AsyncClient(timeout=timeout) as client:
                                async with client.stream(
                                        method=method,
                                        url=url_with_query,
                                        headers=headers,
                                        content=body_bytes,
                                ) as upstream:
                                        async for chunk in upstream.aiter_raw():
                                                # Forward raw bytes exactly as they arrive
                                                yield chunk

                # SSE / streamed JSON (OpenAI-style)
                return StreamingResponse(
                        event_stream(),
                        media_type="text/event-stream",
                )

        try:
                async with httpx.AsyncClient(timeout=600.0) as client:
                        resp = await client.request(
                                method=method,
                                url=url_with_query,
                                headers=headers,
                                content=body_bytes if body_bytes is not None else await request.body()
                        )
        except Exception as e:
                # Try another server if available?
                raise HTTPException(status_code=502, detail=f"Upstream error: {e}")

        # Pass through status, headers, body
        excluded_headers = {"content-encoding", "transfer-encoding", "connection"}
        response_headers = {
                k: v for k, v in resp.headers.items()
                if k.lower() not in excluded_headers
        }

        return Response(
                content=resp.content,
                status_code=resp.status_code,
                headers=response_headers,
                media_type=resp.headers.get("content-type")
        )


# -------------------------------------------------
# Uvicorn entrypoint
# -------------------------------------------------

if __name__ == "__main__":
        import uvicorn
        uvicorn.run("vsProxyGPT:app", host="0.0.0.0", port=7001, reload=False)
