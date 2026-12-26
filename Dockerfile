FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[dev]"

COPY . .

ENTRYPOINT ["python", "-m", "chess_ai.interfaces.uci"]
