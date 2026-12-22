# Базовый образ Python
FROM python:3.11-slim

# Рабочая директория
WORKDIR /app

# Системные зависимости для OpenCV (libgl1 вместо устаревшего libgl1-mesa-glx)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Копируем зависимости и устанавливаем
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем код проекта
COPY . .

# Открываем порт (Render автоматически переопределяет переменную PORT)
EXPOSE 8000

# Команда запуска с поддержкой переменной окружения PORT от Render
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]