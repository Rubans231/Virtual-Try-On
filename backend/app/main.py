import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.api import api_router
from app.core.celery_app import celery_app
from app.core.config import settings
from app.core.logging_config import setup_logging
from app.db.base import Base
from app.db.session import engine

# Setup structured logging (LOG_LEVEL / LOG_FORMAT in .env; defaults to the
# same plain INFO-level output as before if left unset).
setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Create Tables & Extensions
    try:
        logger.info("Creating database tables...")

        # Enable pgvector extension
        from sqlalchemy import text

        with engine.connect() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            connection.commit()
            # Migration: Add embedding column if not exists (for existing tables)
            try:
                connection.execute(
                    text(
                        "ALTER TABLE garments ADD COLUMN IF NOT EXISTS embedding vector(384)"
                    )
                )
                connection.commit()
            except Exception as e:
                logger.warning(f"Migration warning (embedding column): {e}")

        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created.")
    except Exception as e:
        logger.error(f"Error creating database tables: {e}")

    # Startup: Check Celery Connection
    try:
        logger.info(
            f"Checking Celery Broker connection at {settings.CELERY_BROKER_URL}..."
        )
        # Use a short timeout for the check
        with celery_app.connection_or_acquire() as conn:
            conn.ensure_connection(max_retries=3, interval_start=1, interval_step=1)
            logger.info("Successfully connected to Celery Broker (RabbitMQ).")
    except Exception as e:
        logger.error(f"Failed to connect to Celery Broker: {e}")
        logger.warning("Application will continue, but background tasks may fail.")

    yield
    # Shutdown logic (if any)


app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan,
)

from fastapi.staticfiles import StaticFiles

app.mount("/media", StaticFiles(directory="media"), name="media")


# Set all CORS enabled origins — both frontends (React on :3000, SvelteKit
# on :5173) need to be allowed, or the browser silently blocks every
# fetch() from whichever one isn't listed (this is exactly what caused
# garments to process successfully server-side but never appear in the
# Svelte frontend: its origin wasn't allowed, so every list/status/backend
# request failed in the browser before ever reaching FastAPI).
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.API_V1_STR)


@app.get("/health")
def health_check():
    return {"status": "healthy"}
