import secrets

from fastapi import Header, HTTPException

from app.core.config import get_settings


def require_service(x_service_key: str = Header(default="")) -> None:
    expected = get_settings().rag_service_secret
    if not expected:
        raise HTTPException(status_code=503, detail="Service authentication is not configured: set RAG_SERVICE_SECRET on the server")
    if not secrets.compare_digest(x_service_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid service credential")


def require_admin(x_admin_key: str = Header(default="")) -> None:
    expected = get_settings().admin_api_key
    if not expected:
        raise HTTPException(status_code=503, detail="Upload authentication is not configured: set ADMIN_API_KEY on the server")
    if not secrets.compare_digest(x_admin_key.encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="Invalid admin credential")
