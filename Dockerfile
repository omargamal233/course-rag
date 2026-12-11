FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY subjects ./subjects
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "course_rag.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
