FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt
COPY src/data_prep.py src/train.py src/evaluate.py ./src/
COPY .env.example .
CMD ["python", "src/train.py"]
