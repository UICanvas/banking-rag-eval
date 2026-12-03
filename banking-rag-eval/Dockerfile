FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY data ./data
COPY eval ./eval
RUN pip install --no-cache-dir .
ENTRYPOINT ["bankrag"]
CMD ["eval", "--docs", "data/docs", "--golden", "eval/golden.jsonl"]
