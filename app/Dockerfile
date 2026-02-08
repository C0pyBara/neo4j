FROM python:3.11-slim

ENV VENV_PATH="/opt/venv"
RUN python -m venv $VENV_PATH
ENV PATH="$VENV_PATH/bin:$PATH"

WORKDIR /app

# Установим системные зависимости для sentence-transformers (pytorch и т.п.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip
RUN pip install -r /app/requirements.txt

COPY . /app

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
