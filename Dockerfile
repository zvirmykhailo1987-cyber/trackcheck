FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    TRACKCHECK_HOME=/app TRACKCHECK_DEMO=1 TRACKCHECK_DEMO_DIR=/app/demo TRACKCHECK_SESSIONS=/tmp/sessions \
    TRACKCHECK_REPLAY_ONLY=1 PORT=8163 FORWARDED_ALLOW_IPS=127.0.0.1
WORKDIR /app
COPY requirements.lock ./
RUN pip install --no-cache-dir -c requirements.lock anthropic defusedxml fastapi httpx jinja2 mcp numpy opencv-python-headless     python-multipart uvicorn && useradd -u 10001 -m desk
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . && pip check
COPY evals ./evals
COPY docs/simulation.json ./docs/
# the demo dataset is drawn at build time by the user that will read it (stored objects are private to their owner);
# every visitor works on a private copy of its small database in /tmp
RUN mkdir /app/demo && chown 10001 /app/demo
USER 10001
RUN python -c "from pathlib import Path; from trackcheck.demo import build_demo; build_demo(Path('/app/demo'))"
EXPOSE 8163
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8163/health').status==200 else 1)"
CMD ["sh", "-c", "uvicorn 'trackcheck.web:create_app' --factory --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips=${FORWARDED_ALLOW_IPS}"]
