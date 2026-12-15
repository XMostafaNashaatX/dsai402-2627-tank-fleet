# Slim, CPU-only, deterministic image for Egyptian Lubricants & Industrial Greases Outbound Dispatch.
# Default command runs the <1 min evaluation demo (zero training at runtime).
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Split into smaller layers so Docker Hub uploads commit reliably without single-blob timeouts
COPY requirements.txt .
RUN pip install --no-cache-dir numpy==1.26.4 pandas==2.2.3 matplotlib==3.9.2
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY artifacts/ artifacts/
COPY train.py demo.py README.md ./

RUN mkdir -p results \
    && useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

CMD ["python", "demo.py"]
