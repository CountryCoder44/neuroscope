FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY packages packages
RUN uv sync --locked --no-dev
EXPOSE 8501
# Listens on every interface inside the container. Publish it to your own machine
# only: docker run --rm -p 127.0.0.1:8501:8501 neuroscope
CMD ["uv", "run", "--no-sync", "neuroscope-studio", "--server.address=0.0.0.0", "--server.headless=true"]
