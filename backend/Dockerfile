FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1. ADD THIS LINE (if missing) to put 'uv' into /bin/
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# 2. System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    git \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 3. Copy requirements
COPY requirements.base.txt requirements.transformer.txt requirements-dev.txt ./

# Force uv to render live progress UI even inside non-interactive Docker build steps
ENV UV_PROGRESS=auto

# 4. Now 'uv' will be recognized and run lightning-fast!
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system \
    -r requirements.base.txt \
    -r requirements.transformer.txt \
    -r requirements-dev.txt

COPY . .

EXPOSE 8000
EXPOSE 8188

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
