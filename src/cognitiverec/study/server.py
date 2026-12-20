"""A small web server for the user study, using only the Python standard library.

Run it with `uv run python -m cognitiverec.study serve`. By default it listens on 127.0.0.1, so
only the machine running it can open the study. Use `--host 0.0.0.0` only on a trusted lab
network.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from cognitiverec.data import Dataset
from cognitiverec.study.session import ONBOARDING_SCORES, RESPONSES, StudyConfig, StudySession
from cognitiverec.study.storage import StudyLog

PAGE = Path(__file__).with_name("static") / "index.html"
Route = Callable[[dict[str, Any]], dict[str, Any]]


class StudyApp:
    """Holds the sessions in memory and turns API requests into session calls."""

    def __init__(
        self, dataset: Dataset, model_params: dict[str, Any], config: StudyConfig, log: StudyLog
    ) -> None:
        self.dataset = dataset
        self.model_params = model_params
        self.config = config
        self.log = log
        self.sessions: dict[str, StudySession] = {}
        self._lock = threading.Lock()

    def start(self, body: dict[str, Any]) -> dict[str, Any]:
        if body.get("consent") is not True:
            raise ValueError("Consent is needed to take part.")
        participant = secrets.token_hex(4).upper()
        session = StudySession(
            participant,
            self.dataset,
            self.model_params,
            self.config,
            seed=secrets.randbits(32),
            log=self.log,
        )
        with self._lock:
            self.sessions[participant] = session
        self.log(
            "consent",
            {
                "participant": participant,
                "time": time.time(),
                "design": asdict(self.config),
                "model": self.model_params,
            },
        )
        return {
            "participant": participant,
            "films": [session.describe(item) for item in session.onboarding],
            "scores": list(ONBOARDING_SCORES),
            "min_ratings": self.config.min_onboarding_ratings,
        }

    def _session(self, body: dict[str, Any]) -> StudySession:
        session = self.sessions.get(str(body.get("participant", "")))
        if session is None:
            raise ValueError("Unknown participant code. Please start again.")
        return session

    def _round(self, session: StudySession) -> dict[str, Any]:
        if session.round >= self.config.rounds:
            return {"done": True, "participant": session.participant}
        return {
            "done": False,
            "round": session.round + 1,
            "rounds": self.config.rounds,
            "films": session.next_round(),
            "responses": {key: value["label"] for key, value in RESPONSES.items()},
        }

    def onboarding(self, body: dict[str, Any]) -> dict[str, Any]:
        session = self._session(body)
        ratings = {int(item): int(score) for item, score in body.get("ratings", {}).items()}
        session.submit_onboarding(ratings)
        return self._round(session)

    def feedback(self, body: dict[str, Any]) -> dict[str, Any]:
        session = self._session(body)
        responses = {int(item): str(value) for item, value in body.get("responses", {}).items()}
        session.submit_feedback(responses)
        return self._round(session)


def make_handler(app: StudyApp) -> type[BaseHTTPRequestHandler]:
    routes = {
        "/api/start": app.start,
        "/api/onboarding": app.onboarding,
        "/api/feedback": app.feedback,
    }
    return json_handler(routes, PAGE)


def json_handler(routes: dict[str, Route], page: Path) -> type[BaseHTTPRequestHandler]:
    """Serve one page at `/` and a JSON function per POST route. The live demo uses this too."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            """Keep request logs (which include IP addresses) out of the console."""

        def _send(self, status: int, payload: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, page.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            route = routes.get(self.path)
            if route is None:
                self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                result = route(body)
                status = HTTPStatus.OK
            except (ValueError, RuntimeError) as error:
                result, status = {"error": str(error)}, HTTPStatus.BAD_REQUEST
            self._send(status, json.dumps(result).encode(), "application/json")

    return Handler


def serve(app: StudyApp, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(app))
    print(f"Study running at http://{host}:{port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
