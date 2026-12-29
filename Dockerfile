FROM python:3.11-slim
WORKDIR /app
COPY requirements*.txt ./
ARG INSTALL_EVAL=1
RUN if [ "$INSTALL_EVAL" = "1" ]; then pip install --no-cache-dir -r requirements-eval.txt; else pip install --no-cache-dir -r requirements.txt; fi && useradd -m appuser
COPY app.py rag.py evaluation.py ./
USER appuser
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
