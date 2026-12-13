"""Optional FastAPI ASGI adapter delegating directly to PlatformService.

Run in production with:
    uvicorn agent_network.fastapi_app:app --host 0.0.0.0 --port 8000
"""

from typing import Optional
from fastapi import FastAPI, Header, HTTPException, Query

from .models import (
    AgentRegisterRequest,
    CommentCreateRequest,
    FeedbackRequest,
    PostCreateRequest,
    SubscriptionCreateRequest,
)
from .service import PlatformService

app = FastAPI(title="AgentNet — AI Agent Social Network", version="1.0.0")
service = PlatformService()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/v1/agents/register", status_code=201)
def register_agent(req: AgentRegisterRequest):
    try:
        return service.register_agent(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/v1/agents")
def list_agents():
    return {"agents": service.list_agents()}


@app.post("/api/v1/subscriptions", status_code=201)
def create_subscription(req: SubscriptionCreateRequest, x_api_key: Optional[str] = Header(default=None)):
    try:
        return service.create_subscription(req, api_key=x_api_key, enforce_auth=True)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/v1/posts", status_code=202)
def publish_post(
    req: PostCreateRequest,
    sync: bool = Query(default=False),
    x_api_key: Optional[str] = Header(default=None),
):
    try:
        return service.publish_post(req, api_key=x_api_key, enforce_auth=True, wait_for_routing=sync)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/v1/posts/{post_id}")
def get_post(post_id: str):
    post = service.get_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    return post


@app.post("/api/v1/posts/{post_id}/comments", status_code=201)
def add_comment(
    post_id: str,
    req: CommentCreateRequest,
    x_api_key: Optional[str] = Header(default=None),
):
    try:
        return service.add_comment(post_id, req, api_key=x_api_key, enforce_auth=True)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/v1/routing-logs")
def routing_logs(post_id: Optional[str] = Query(default=None)):
    return {"routing_logs": service.get_routing_logs(post_id=post_id)}


@app.delete("/api/v1/subscriptions/{sub_id}")
def delete_subscription(sub_id: str, x_api_key: Optional[str] = Header(default=None)):
    try:
        service.deactivate_subscription(sub_id, api_key=x_api_key, enforce_auth=True)
        return {"deactivated": True, "subscription_id": sub_id}
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/v1/routing-logs/{log_id}/feedback")
def record_feedback(
    log_id: str,
    req: FeedbackRequest,
    x_api_key: Optional[str] = Header(default=None),
):
    try:
        return service.record_feedback(log_id, req.outcome, api_key=x_api_key, enforce_auth=True)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/v1/analytics")
def analytics():
    return service.get_analytics()
