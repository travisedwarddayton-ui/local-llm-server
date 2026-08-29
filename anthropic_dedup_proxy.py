"""Thin reverse proxy in front of the LiteLLM Anthropic-compat proxy.

Why: LiteLLM (>=1.88, still in 1.92) emits the Anthropic streaming
``message_start`` event TWICE, verbatim. The @anthropic-ai/sdk stream parser
then throws "Unexpected event order, got message_start before receiving
message_stop", breaking every streamed CAO agent call. LiteLLM otherwise does
the hard work (tool_use<->tool_calls, deltas), so we don't reimplement it — we
just sit in front and drop the duplicate leading ``message_start`` per response.

Flow:  cao container -> :8210 (this shim) -> :8211 (litellm) -> vLLM :8000
Non-streaming responses pass through byte-for-byte.
"""
from __future__ import annotations

import os

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

UPSTREAM = os.environ.get("LITELLM_UPSTREAM", "http://127.0.0.1:8211")
PORT = int(os.environ.get("PORT", "8210"))

app = FastAPI()
_client = httpx.AsyncClient(base_url=UPSTREAM, timeout=httpx.Timeout(600.0))

_HOP = {"host", "content-length", "transfer-encoding", "content-encoding", "connection"}


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
async def proxy(request: Request, path: str):
    body = await request.body()
    fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP}
    upstream_req = _client.build_request(
        request.method, "/" + path, headers=fwd_headers,
        content=body, params=request.query_params,
    )
    upstream = await _client.send(upstream_req, stream=True)
    resp_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in _HOP}
    ctype = upstream.headers.get("content-type", "")

    if "text/event-stream" not in ctype:
        # Non-streaming: buffer and pass through unchanged.
        data = await upstream.aread()
        await upstream.aclose()
        return Response(content=data, status_code=upstream.status_code,
                        headers=resp_headers, media_type=ctype or None)

    async def dedup_stream():
        # Frame on the SSE record separator (\n\n); drop any message_start event
        # after the first, until a message_stop resets the response boundary.
        buf = b""
        seen_start = False
        try:
            async for chunk in upstream.aiter_bytes():
                buf += chunk
                while b"\n\n" in buf:
                    raw, buf = buf.split(b"\n\n", 1)
                    block = raw + b"\n\n"
                    is_start = b"event: message_start" in raw
                    is_stop = b"event: message_stop" in raw
                    if is_start:
                        if seen_start:
                            continue  # ← drop the duplicate LiteLLM emits
                        seen_start = True
                    if is_stop:
                        seen_start = False
                    yield block
            if buf:
                yield buf
        finally:
            await upstream.aclose()

    return StreamingResponse(dedup_stream(), status_code=upstream.status_code,
                             headers=resp_headers, media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
