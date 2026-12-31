"""Serve the original Conservatory on a socket assigned to this child alone."""
import asyncio
import hmac
import http.client
import json
import logging
import socket
import sys
import threading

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
    from habitat import web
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
            # Task.cancel() alone cannot cancel the broker's native generation thread.
            habitat.stopping.set()
            web.log.info("shutdown requested")
            if not loop.is_closed():
                loop.call_soon_threadsafe(setattr, server, "should_exit", True)

        threading.Thread(target=stop_on_disconnect, daemon=True).start()
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Server exited during launch")
                await asyncio.sleep(.05)
            await asyncio.to_thread(verify, port, session.cookie)
            send(port=port, secret=secret)
            ready = asyncio.create_task(session.connected.wait())
            try:
                done, _ = await asyncio.wait({task, ready}, timeout=45, return_when=asyncio.FIRST_COMPLETED)
                if ready not in done or task.done():
                    raise RuntimeError("Event stream did not open")
            finally:
                ready.cancel()
            send(connected=True)
            while not task.done() and not habitat.stopping.is_set():
                await asyncio.wait({task}, timeout=3)
                if task.done() or habitat.stopping.is_set():
                    break
                await asyncio.to_thread(verify, port, session.cookie)
                if habitat.last_error and not habitat.host.loaded and not habitat.progress()["failed"]:
                    send(error="model")
                    break
                send(heartbeat=True)
        finally:
            habitat.stopping.set()
            server.should_exit = True
            await task


def serve(cfg, send):
    # The private stdin pipe also closes if the host crashes.
    # Keep only web timing events, never access logs, model output or request bodies.
    from habitat import web
    from logging.handlers import RotatingFileHandler
    sink = RotatingFileHandler(cfg.root.parent / "inference.log", maxBytes=262144, backupCount=1)
    sink.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    markers = ("shutdown ", "inference stage=", "reply id=", "reply worker failed:", "wake failed:")
    sink.addFilter(lambda record: isinstance(record.msg, str) and record.msg.startswith(markers))
    web.log.addHandler(sink)
    web.log.setLevel(logging.INFO)
    try:
        asyncio.run(run(cfg, send))
        web.log.info("shutdown completed")
    finally:
        web.log.removeHandler(sink)
        sink.close()
