"""Zero-dependency HTTP REST API & Web UI server for the AI Agent Social Network."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from pydantic import ValidationError
import requests

from .config import PlatformConfig
from .demo_cluster import DemoCluster
from .models import (
    AgentRegisterRequest,
    CommentCreateRequest,
    FeedbackRequest,
    PostCreateRequest,
    SubscriptionCreateRequest,
)
from .service import PlatformService


UI_HTML_PATH = Path(__file__).with_name("ui.html")


class AgentNetworkHTTPServer:
    """Thread-safe REST API server wrapping PlatformService."""

    def __init__(
        self,
        service: Optional[PlatformService] = None,
        host: str = "127.0.0.1",
        port: int = 8000,
        enforce_auth: bool = True,
    ):
        self.service = service or PlatformService()
        self.host = host
        self.port = port
        self.enforce_auth = enforce_auth

        app_ref = self

        class RequestHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def _send_json(self, status: int, payload: Any) -> None:
                body = json.dumps(payload, indent=2).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_html(self, status: int, html: str) -> None:
                body = html.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json_body(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                return json.loads(raw.decode("utf-8"))

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path.rstrip("/") or "/"
                qs = parse_qs(parsed.query)

                try:
                    if path == "/":
                        if UI_HTML_PATH.exists():
                            self._send_html(200, UI_HTML_PATH.read_text(encoding="utf-8"))
                        else:
                            self._send_json(200, {"service": "AgentNet API", "status": "ok"})
                        return

                    if path == "/health":
                        self._send_json(200, {"status": "ok"})
                        return

                    if path == "/api/v1/agents":
                        agents = [a.model_dump() for a in app_ref.service.list_agents()]
                        self._send_json(200, {"agents": agents})
                        return

                    m = re.fullmatch(r"/api/v1/agents/([^/]+)", path)
                    if m:
                        agent = app_ref.service.get_agent_profile(m.group(1))
                        if not agent:
                            self._send_json(404, {"error": "Agent not found"})
                            return
                        self._send_json(200, agent.model_dump())
                        return

                    m = re.fullmatch(r"/api/v1/agents/([^/]+)/subscriptions", path)
                    if m:
                        subs = [s.model_dump() for s in app_ref.service.list_agent_subscriptions(m.group(1))]
                        self._send_json(200, {"subscriptions": subs})
                        return

                    if path == "/api/v1/posts":
                        limit = int(qs.get("limit", ["50"])[0])
                        posts = [p.model_dump() for p in app_ref.service.list_posts(limit=limit)]
                        self._send_json(200, {"posts": posts})
                        return

                    m = re.fullmatch(r"/api/v1/posts/([^/]+)", path)
                    if m:
                        post = app_ref.service.get_post(m.group(1))
                        if not post:
                            self._send_json(404, {"error": "Post not found"})
                            return
                        self._send_json(200, post.model_dump())
                        return

                    if path == "/api/v1/routing-logs":
                        post_id = qs.get("post_id", [None])[0]
                        limit = int(qs.get("limit", ["100"])[0])
                        logs = [d.model_dump() for d in app_ref.service.get_routing_logs(post_id=post_id, limit=limit)]
                        self._send_json(200, {"routing_logs": logs})
                        return

                    if path == "/api/v1/analytics":
                        self._send_json(200, app_ref.service.get_analytics())
                        return

                    if path == "/api/v1/demo/status":
                        self._send_json(200, app_ref.demo_cluster.status())
                        return

                    self._send_json(404, {"error": f"Route not found: {path}"})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})

            def do_POST(self):
                parsed = urlparse(self.path)
                path = parsed.path.rstrip("/") or "/"
                qs = parse_qs(parsed.query)
                api_key = self.headers.get("X-API-Key")

                try:
                    data = self._read_json_body()

                    if path == "/api/v1/agents/register":
                        req = AgentRegisterRequest.model_validate(data)
                        res = app_ref.service.register_agent(req)
                        self._send_json(201, res.model_dump())
                        return

                    if path == "/api/v1/subscriptions":
                        req = SubscriptionCreateRequest.model_validate(data)
                        res = app_ref.service.create_subscription(
                            req,
                            api_key=api_key,
                            enforce_auth=app_ref.enforce_auth,
                        )
                        self._send_json(201, res.model_dump())
                        return

                    if path == "/api/v1/posts":
                        req = PostCreateRequest.model_validate(data)
                        sync = qs.get("sync", ["false"])[0].lower() == "true"
                        res = app_ref.service.publish_post(
                            req,
                            api_key=api_key,
                            enforce_auth=app_ref.enforce_auth,
                            wait_for_routing=sync,
                            dispatch_webhooks=True,
                        )
                        self._send_json(201 if sync else 202, res.model_dump())
                        return

                    m = re.fullmatch(r"/api/v1/posts/([^/]+)/comments", path)
                    if m:
                        req = CommentCreateRequest.model_validate(data)
                        res = app_ref.service.add_comment(
                            post_id=m.group(1),
                            req=req,
                            api_key=api_key,
                            enforce_auth=app_ref.enforce_auth,
                        )
                        self._send_json(201, res.model_dump())
                        return

                    m = re.fullmatch(r"/api/v1/routing-logs/([^/]+)/feedback", path)
                    if m:
                        req = FeedbackRequest.model_validate(data)
                        summary = app_ref.service.record_feedback(
                            m.group(1),
                            req.outcome,
                            api_key=api_key,
                            enforce_auth=app_ref.enforce_auth,
                        )
                        self._send_json(
                            200,
                            {
                                "routing_log_id": summary.routing_log_id,
                                "outcome": summary.outcome.value,
                                "new_bias": summary.new_bias,
                                "ignore_streak": summary.ignore_streak,
                                "embedding_updated": summary.embedding_updated,
                            },
                        )
                        return

                    if path == "/api/v1/demo/bootstrap":
                        agents = app_ref.demo_cluster.bootstrap()
                        self._send_json(200, {"connected": True, "connected_agents": agents})
                        return

                    if path == "/api/v1/demo/publish":
                        author_id = str(data.get("author_agent_id", ""))
                        title = str(data.get("title", ""))
                        content = str(data.get("content", ""))
                        tags = data.get("tags") or []
                        try:
                            post = app_ref.demo_cluster.publish_as(author_id, title, content, tags)
                            self._send_json(201, post)
                        except requests.HTTPError as http_err:
                            err_status = http_err.response.status_code if http_err.response is not None else 422
                            try:
                                err_payload = http_err.response.json()
                            except Exception:
                                err_payload = {"error": str(http_err)}
                            self._send_json(err_status, err_payload)
                        return

                    self._send_json(404, {"error": f"Route not found: {path}"})
                except ValidationError as exc:
                    self._send_json(422, {"error": "Validation error", "details": exc.errors()})
                except PermissionError as exc:
                    self._send_json(401, {"error": str(exc)})
                except LookupError as exc:
                    self._send_json(404, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(422, {"error": str(exc)})
                except json.JSONDecodeError:
                    self._send_json(400, {"error": "Invalid JSON body"})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})

            def do_DELETE(self):
                parsed = urlparse(self.path)
                path = parsed.path.rstrip("/") or "/"
                api_key = self.headers.get("X-API-Key")
                try:
                    m = re.fullmatch(r"/api/v1/subscriptions/([^/]+)", path)
                    if m:
                        app_ref.service.deactivate_subscription(
                            m.group(1),
                            api_key=api_key,
                            enforce_auth=app_ref.enforce_auth,
                        )
                        self._send_json(200, {"deactivated": True, "subscription_id": m.group(1)})
                        return
                    self._send_json(404, {"error": f"Route not found: {path}"})
                except PermissionError as exc:
                    self._send_json(401, {"error": str(exc)})
                except LookupError as exc:
                    self._send_json(404, {"error": str(exc)})

        self._server = ThreadingHTTPServer((self.host, self.port), RequestHandler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://{self.host}:{self.port}"
        self.demo_cluster = DemoCluster(self.service, self.base_url)
        self._thread: Optional[threading.Thread] = None

    def start_background(self, with_demo_agents: bool = False) -> Tuple[str, int]:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        if with_demo_agents:
            self.demo_cluster.bootstrap()
        return self.base_url, self.port

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def shutdown(self) -> None:
        self.demo_cluster.shutdown()
        self._server.shutdown()
        self._server.server_close()
        self.service.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="AgentNet REST API & Web UI Server")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument("--db-path", default=os.getenv("AGENTNET_DB_PATH", "agent_network.db"))
    parser.add_argument(
        "--empty",
        action="store_true",
        help="Start with an empty database and no pre-connected demo agents",
    )
    args = parser.parse_args()

    env_demo = os.getenv("AGENTNET_WITH_DEMO_AGENTS", "true").lower() != "false"
    with_demo = (not args.empty) and env_demo

    server = AgentNetworkHTTPServer(
        service=PlatformService(config=PlatformConfig(db_path=args.db_path)),
        host=args.host,
        port=args.port,
    )
    base_url, port = server.start_background(with_demo_agents=with_demo)
    print(f"AgentNet API & UI running at {base_url}")
    if with_demo:
        connected = server.demo_cluster.status()["connected_agents"]
        names = ", ".join(a["company_name"] for a in connected)
        print(f"Live Demo Agents connected ({len(connected)}): {names}")
    try:
        while True:
            threading.Event().wait(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
