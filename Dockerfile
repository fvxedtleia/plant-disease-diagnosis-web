FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NO_BROWSER=1 \
    PORT=7860 \
    MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

# системные библиотеки для torch / Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-сборка PyTorch (без CUDA — образ заметно легче)
RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.6.0+cpu torchvision==0.21.0+cpu

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

COPY . /app

# Hugging Face Spaces запускает контейнер от пользователя 1000
RUN useradd -m -u 1000 user && \
    mkdir -p /app/uploads /app/data /tmp/mpl && \
    chown -R 1000:1000 /app /tmp/mpl

USER 1000

EXPOSE 7860

CMD ["sh", "-c", "waitress-serve --listen=0.0.0.0:${PORT:-7860} --threads=4 wsgi:application"]
