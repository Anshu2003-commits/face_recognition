FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 FACETRACK_DATA_DIR=/data
COPY requirements.txt .
# headless OpenCV: no GUI/libGL needed inside the container
RUN sed -i "s/^opencv-python/opencv-python-headless/" requirements.txt && pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY static ./static
COPY scripts ./scripts
RUN python scripts/download_models.py
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
