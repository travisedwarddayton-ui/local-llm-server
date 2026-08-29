#!/usr/bin/env python3
"""Minimal chat web UI for the local vLLM server (:8000, model qwen3-30b).

Serves a single-page UI and proxies two backends so the browser never fights CORS:
  POST /api/chat   -> vLLM /v1/chat/completions (SSE streaming passthrough)
  POST /api/ensure -> GPU swap service :8098 /ensure {"mode":"chat"}
  GET  /api/health -> vLLM reachability + swap-service resident mode

Chat history persists in the Deathstar-Lakehouse (LanceDB db "ChatGPT",
tables chats/messages) at /mnt/projects/Deathstar-Lakehouse:
  GET    /api/chats            -> conversation list, newest first
  GET    /api/chats/{chat_id}  -> ordered messages of one conversation
  POST   /api/chats/{chat_id}  -> upsert {title, messages:[{role,content,ts}]}
  DELETE /api/chats/{chat_id}  -> remove a conversation
"""
import pathlib
import re
import time

import httpx
import lancedb
import pyarrow as pa
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

VLLM = "http://127.0.0.1:8000"
SWAP = "http://127.0.0.1:8098"
HERE = pathlib.Path(__file__).parent
LAKE = pathlib.Path("/mnt/projects/Deathstar-Lakehouse/lance/ChatGPT")
CHAT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

SYSTEM_PROMPT = (
    "Answer directly and completely. The user is a competent adult; give them the "
    "substance of what they asked. Do not add legal, medical, or safety disclaimers, "
    "do not moralize, and do not tell them to consult a professional unless they ask. "
    "If a question touches on law or regulation, answer the question that was asked "
    "instead of lecturing about legality. No boilerplate warnings, no hedging."
)

app = FastAPI()


@app.get("/")
async def index():
    return FileResponse(HERE / "index.html")


@app.get("/api/health")
async def health():
    out = {"vllm": False, "resident": None}
    async with httpx.AsyncClient(timeout=4) as c:
        try:
            r = await c.get(f"{VLLM}/v1/models")
            out["vllm"] = r.status_code == 200
        except httpx.HTTPError:
            pass
        try:
            r = await c.get(f"{SWAP}/status")
            out["resident"] = r.json().get("resident")
        except (httpx.HTTPError, ValueError):
            pass
    return out


_lake = None


def lake():
    global _lake
    if _lake is None:
        db = lancedb.connect(LAKE)
        existing = set(db.list_tables().tables)
        if "chats" not in existing:
            db.create_table("chats", schema=pa.schema(
                [("chat_id", pa.string()), ("title", pa.string()),
                 ("created", pa.float64()), ("updated", pa.float64())]))
        if "messages" not in existing:
            db.create_table("messages", schema=pa.schema(
                [("key", pa.string()), ("chat_id", pa.string()), ("seq", pa.int64()),
                 ("role", pa.string()), ("content", pa.string()), ("ts", pa.float64())]))
        _lake = db
    return _lake


@app.get("/api/chats")
def list_chats():
    rows = lake().open_table("chats").search().limit(100000).to_arrow().to_pylist()
    rows.sort(key=lambda r: r["updated"], reverse=True)
    return rows


@app.get("/api/chats/{chat_id}")
def get_chat(chat_id: str):
    if not CHAT_ID.match(chat_id):
        return JSONResponse({"error": "bad chat_id"}, status_code=400)
    rows = (lake().open_table("messages").search()
            .where(f"chat_id = '{chat_id}'").limit(100000).to_arrow().to_pylist())
    rows.sort(key=lambda r: r["seq"])
    return [{"role": r["role"], "content": r["content"], "ts": r["ts"]} for r in rows]


@app.post("/api/chats/{chat_id}")
async def upsert_chat(chat_id: str, request: Request):
    if not CHAT_ID.match(chat_id):
        return JSONResponse({"error": "bad chat_id"}, status_code=400)
    body = await request.json()
    msgs = body.get("messages") or []
    if not msgs:
        return {"ok": True, "stored": 0}
    now = time.time()
    rows = [{"key": f"{chat_id}:{i:06d}", "chat_id": chat_id, "seq": i,
             "role": m.get("role", "user"), "content": m.get("content", ""),
             "ts": float(m.get("ts") or now)} for i, m in enumerate(msgs)]
    (lake().open_table("messages").merge_insert("key")
     .when_matched_update_all().when_not_matched_insert_all().execute(rows))
    title = (body.get("title") or "").strip() or "Untitled chat"
    prior = (lake().open_table("chats").search()
             .where(f"chat_id = '{chat_id}'").limit(1).to_arrow().to_pylist())
    created = prior[0]["created"] if prior else now
    (lake().open_table("chats").merge_insert("chat_id")
     .when_matched_update_all().when_not_matched_insert_all()
     .execute([{"chat_id": chat_id, "title": title[:80], "created": created, "updated": now}]))
    return {"ok": True, "stored": len(rows)}


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str):
    if not CHAT_ID.match(chat_id):
        return JSONResponse({"error": "bad chat_id"}, status_code=400)
    lake().open_table("messages").delete(f"chat_id = '{chat_id}'")
    lake().open_table("chats").delete(f"chat_id = '{chat_id}'")
    return {"ok": True}


@app.post("/api/ensure")
async def ensure_chat():
    async with httpx.AsyncClient(timeout=180) as c:
        try:
            r = await c.post(f"{SWAP}/ensure", json={"mode": "chat"})
            return JSONResponse(r.json(), status_code=r.status_code)
        except httpx.HTTPError as e:
            return JSONResponse({"error": str(e)}, status_code=502)


@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    body["model"] = "qwen3-30b"
    body["stream"] = True
    msgs = body.get("messages") or []
    if not any(m.get("role") == "system" for m in msgs):
        body["messages"] = [{"role": "system", "content": SYSTEM_PROMPT}] + msgs

    async def relay():
        async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=5)) as c:
            try:
                async with c.stream("POST", f"{VLLM}/v1/chat/completions", json=body) as r:
                    if r.status_code != 200:
                        detail = (await r.aread()).decode(errors="replace")[:500]
                        yield f'data: {{"proxy_error": {r.status_code}, "detail": {detail!r}}}\n\n'
                        return
                    async for chunk in r.aiter_bytes():
                        yield chunk
            except httpx.HTTPError as e:
                yield f'data: {{"proxy_error": 502, "detail": "{type(e).__name__}: vLLM unreachable"}}\n\n'

    return StreamingResponse(relay(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8033)
