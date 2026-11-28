FROM python:3.12.16-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HOME=/tmp
WORKDIR /srv/rahbar
RUN pip install --no-cache-dir httpx==0.28.1 PyYAML==6.0.2
COPY eval/*.py eval/*.json eval/*.jsonl ./eval/
COPY indexer/pipeline ./indexer/pipeline
COPY scripts/trace_report.py ./scripts/trace_report.py
USER 10001:10001
