"""API v1 路由聚合。"""

from fastapi import APIRouter

from app.api.v1 import demo

api_router = APIRouter(prefix="/api/v1", tags=["v1"])
api_router.include_router(demo.router, prefix="/demo", tags=["demo"])
