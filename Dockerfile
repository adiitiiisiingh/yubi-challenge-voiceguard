# Pinned base image. Runtime has ZERO third-party dependencies (stdlib only), so the
# build cannot drift; the test dependencies are pinned in requirements.lock.
FROM python:3.12.7-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app

COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

COPY src ./src
COPY tests ./tests
COPY data ./data
COPY pyproject.toml README.md ./

# Fail the build if the invariant test-suite does not pass.
RUN python -m pytest -q -x

CMD ["python", "-m", "voiceguard.cli", "demo"]
