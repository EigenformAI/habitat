"""Serve the original Conservatory on a socket assigned to this child alone."""
import asyncio
import hmac
import http.client
import json
import os
import socket
import sys
import threading
import time

import uvicorn
from fastapi.responses import Response


class LocalSession:
    def __init__(self, app, port, secret):
        self.app = app
        self.connected = asyncio.Event()
        self.host = f"127.0.0.1:{port}".encode()
        self.origin = b"http://" + self.host
        self.cookie = b"habitat_" + str(port).encode() + b"=" + secret.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            return await send({"type": "websocket.close", "code": 1008})
        headers = dict(scope["headers"])
        cookies = headers.get(b"cookie", b"").split(b";")
        origin = headers.get(b"origin")
        if (headers.get(b"host") != self.host
                or not any(hmac.compare_digest(c.strip(), self.cookie) for c in cookies)
                or (origin is not None and origin != self.origin)
                or (scope["method"] != "GET" and origin != self.origin)):
            return await Response(status_code=403)(scope, receive, send)

        async def protected(event):
            if event["type"] == "http.response.start":
                event["headers"].extend([
                    (b"cache-control", b"no-store"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"x-content-type-options", b"nosniff"),
                    (b"content-security-policy", b"default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'"),
                ])
            await send(event)
            if (scope["path"] == "/api/events" and event["type"] == "http.response.body"
                    and event.get("more_body") and event.get("body")):
                self.connected.set()

        await self.app(scope, receive, protected)


def verify(port, cookie):
    for path in ("/", "/api/state"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
        try:
            conn.request("GET", path, headers={"Cookie": cookie.decode()})
            response = conn.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError("Server unavailable")
            if path == "/" and b"/static/app.js" not in data:
                raise RuntimeError("Missing Conservatory assets")
            if path == "/api/state" and not json.loads(data)["agents"]:
                raise RuntimeError("Missing room state")
        finally:
            conn.close()


async def run(cfg, send):
    from habitat.web import WebHabitat, create_app
    from secrets import token_hex
    secret = token_hex(32)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        habitat = WebHabitat(cfg)
        session = LocalSession(create_app(habitat), port, secret)
        server = uvicorn.Server(uvicorn.Config(session, proxy_headers=False, access_log=False,
                                               lifespan="on", timeout_graceful_shutdown=3))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        loop = asyncio.get_running_loop()

        def stop_on_disconnect():
            sys.stdin.readline()
            try:
                loop.call_soon_threadsafe(setattr, server, "should_exit", True)
            finally:
                # A busy model worker can outlive ASGI shutdown and the native host.
                time.sleep(8)
                os._exit(1)

        threading.Thread(target=stop_on_disconnect, daemon=True).start()
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Server exited during launch")
                await asyncio.sleep(.05)
            await asyncio.to_thread(verify, port, session.cookie)
            send(port=port, secret=secret)
            await asyncio.wait_for(session.connected.wait(), timeout=45)
            send(connected=True)
            while not task.done():
                await asyncio.sleep(3)
                await asyncio.to_thread(verify, port, session.cookie)
                if habitat.last_error and not habitat.host.loaded:
                    send(error="model")
                    break
                send(heartbeat=True)
        finally:
            server.should_exit = True
            await task


def serve(cfg, send):
    # The private stdin pipe also closes if the host crashes.
    asyncio.run(run(cfg, send))
