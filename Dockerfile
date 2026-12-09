FROM python:3.13-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY acoustic.py detect.py echo.py recording.py words.txt server.py ./
COPY web/ web/
COPY models/ models/
USER 65534:65534
EXPOSE 8765
CMD ["python", "server.py"]
