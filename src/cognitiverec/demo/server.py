"""Web routes for the live demo. Sessions live in memory and nothing is written to disk."""

from __future__ import annotations

import secrets
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from cognitiverec.demo.engine import MIN_START, NOT_FOR_ME, DemoService, Visitor
from cognitiverec.study.server import Route, json_handler

PAGE = Path(__file__).with_name("static") / "index.html"
MAX_VISITORS = 50  # each holds a fitted model, so the oldest is dropped beyond this


class DemoApp:
    """Turns requests into calls on the service, one at a time."""

    def __init__(self, service: DemoService) -> None:
        self.service = service
        self.visitors: dict[str, Visitor] = {}
        self._lock = threading.Lock()

    def routes(self) -> dict[str, Route]:
        calls = {
            "/api/films": lambda body: {
                "films": self.service.well_known(),
                "minimum": MIN_START,
                "genres": self.service.genres,
            },
            "/api/start": self.start,
            "/api/rate": self.rate,
            "/api/switch": self.switch,
            "/api/search": self.search,
            "/api/replay": lambda body: self.service.replay_one(),
            "/api/replay-many": lambda body: self.service.replay_many(),
        }
        return {path: self._one_at_a_time(call) for path, call in calls.items()}

    def _one_at_a_time(self, call: Route) -> Route:
        def locked(body: dict[str, Any]) -> dict[str, Any]:
            with self._lock:
                return call(body)

        return locked

    def _visitor(self, body: dict[str, Any]) -> Visitor:
        visitor = self.visitors.get(str(body.get("visitor", "")))
        if visitor is None:
            raise ValueError("This session has ended. Please start again.")
        return visitor

    def start(self, body: dict[str, Any]) -> dict[str, Any]:
        if body.get("member"):
            visitor = self.service.visitor_from_member()
        else:
            visitor = self.service.visitor_from_likes([int(f) for f in body.get("likes", [])])
        key = secrets.token_urlsafe(12)
        self.visitors[key] = visitor
        while len(self.visitors) > MAX_VISITORS:
            del self.visitors[next(iter(self.visitors))]
        return {"visitor": key, **visitor.page()}

    def rate(self, body: dict[str, Any]) -> dict[str, Any]:
        visitor = self._visitor(body)
        visitor.rate(int(body.get("film", -1)), int(body.get("stars", NOT_FOR_ME)))
        return visitor.page()

    def switch(self, body: dict[str, Any]) -> dict[str, Any]:
        visitor = self._visitor(body)
        visitor.configure(bool(body.get("learn_from_dislikes")), bool(body.get("lesser_known")))
        return visitor.page()

    def search(self, body: dict[str, Any]) -> dict[str, Any]:
        """Search works before a visitor has started, so that any film can be a first pick."""
        visitor = self.visitors.get(str(body.get("visitor") or ""))
        return self.service.search(
            str(body.get("text", "")),
            str(body.get("genre", "")),
            int(body.get("start", 0)),
            visitor.stars if visitor else None,
        )


def serve(app: DemoApp, host: str = "127.0.0.1", port: int = 8010) -> None:
    server = ThreadingHTTPServer((host, port), json_handler(app.routes(), PAGE))
    print(f"Demo running at http://{host}:{port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
