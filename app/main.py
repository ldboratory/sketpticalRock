import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.pipeline.orchestrator import MeetingPipeline
from app.routes.upload import router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.output_dir.mkdir(parents=True, exist_ok=True)

    app.state.pipeline = MeetingPipeline(settings)
    logger.info("Meeting pipeline initialized")

    yield

    # Shutdown
    logger.info("Shutting down")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Meeting Minutes Generator",
        description="오프라인 회의록 자동 생성 시스템",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
