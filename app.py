"""
Серверная часть приложения для подсчёта занятых парковочных мест.

FastAPI-приложение:
- Раздаёт фронтенд (static/) и API на одном домене.
- Эндпоинт POST /detect принимает изображение, порог уверенности
  и общее количество парковочных мест.
- Возвращает JSON с количеством найденных машин, свободных мест
  и base64-картинку с рамками.

Модель загружается один раз при старте сервера через lifespan.
"""

import base64
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

# --- Конфигурация ---
BASE_DIR = Path(__file__).parent

# Путь к обученным весам
MODEL_PATH = BASE_DIR / "runs" / "detect" / "runs" / "train_cars" / "weights" / "best.pt"

# Путь к статике (фронтенд)
STATIC_DIR = BASE_DIR / "static"

# Путь к index.html
INDEX_HTML = STATIC_DIR / "index.html"

# Цвет рамок (BGR для OpenCV) — синий
BOX_COLOR = (224, 111, 59)

# Глобальная переменная для модели
model: Optional[YOLO] = None


# --- Lifespan: загрузка модели при старте ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загружает модель при старте, освобождает ресурсы при остановке."""
    global model
    print(f"Загрузка модели из: {MODEL_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))
    print("Модель загружена успешно.")
    yield
    print("Сервер остановлен.")


# --- Инициализация приложения ---
app = FastAPI(
    title="Подсчёт парковочных мест",
    description="API для детекции машин и подсчёта занятых/свободных мест на парковке.",
    version="1.0.0",
    lifespan=lifespan,
)

# Раздаём статику (HTML/JS/CSS) по пути /static/
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --- Вспомогательные функции ---
def draw_detections(image: np.ndarray, detections: list) -> np.ndarray:
    """
    Рисует рамки и подписи на изображении.
    Возвращает изображение с отрисованными детекциями.
    """
    img_copy = image.copy()
    height, width = img_copy.shape[:2]

    for det in detections:
        x_center = det["x_center"] * width
        y_center = det["y_center"] * height
        w = det["width_px"]
        h = det["height_px"]

        x1 = int(x_center - w / 2)
        y1 = int(y_center - h / 2)
        x2 = int(x_center + w / 2)
        y2 = int(y_center + h / 2)

        cv2.rectangle(img_copy, (x1, y1), (x2, y2), BOX_COLOR, 2)

        label = f"{det['class']} {det['confidence']:.2f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.rectangle(img_copy, (x1, y1 - label_size[1] - 4), (x1 + label_size[0], y1), BOX_COLOR, -1)
        cv2.putText(
            img_copy, label, (x1, y1 - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )

    return img_copy


def image_to_base64(image: np.ndarray) -> str:
    """Кодирует изображение в base64 строку."""
    _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buffer).decode("utf-8")


# --- Эндпоинты ---
@app.get("/")
async def root():
    """Главная страница приложения — отдаёт index.html."""
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=500, detail="Файл index.html не найден в папке static/")
    return FileResponse(str(INDEX_HTML), media_type="text/html")


@app.post("/detect")
async def detect_cars(
    file: UploadFile = File(..., description="Изображение с камеры парковки (JPG/PNG)"),
    conf: float = Form(0.25, description="Порог уверенности модели (0.05-0.95)"),
    total_spaces: int = Form(20, description="Общее количество парковочных мест"),
):
    """
    Детектирует автомобили на изображении и подсчитывает занятые/свободные места.

    Параметры:
    - file: изображение (JPG/PNG).
    - conf: порог уверенности модели (по умолчанию 0.25).
    - total_spaces: общее количество парковочных мест (по умолчанию 20).

    Возвращает:
    - JSON с количеством занятых/свободных мест, процентом загрузки,
      детекциями и base64-картинкой с рамками.
    """
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Поддерживаются только форматы JPG и PNG.")

    try:
        contents = await file.read()
        image_array = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Не удалось декодировать изображение.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ошибка чтения файла: {str(e)}")

    height, width = image.shape[:2]

    try:
        results = model.predict(source=image, conf=conf, verbose=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка модели: {str(e)}")

    detections = []
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        boxes = results[0].boxes
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        xywhn = boxes.xywhn.cpu().numpy()

        for cls_id, conf_val, (xc, yc, w_norm, h_norm) in zip(cls_ids, confs, xywhn):
            width_px = int(w_norm * width)
            height_px = int(h_norm * height)

            detections.append({
                "id": len(detections) + 1,
                "class": "car",
                "confidence": float(conf_val),
                "x_center": float(xc),
                "y_center": float(yc),
                "width_px": width_px,
                "height_px": height_px,
            })

    occupied = len(detections)
    free = max(0, total_spaces - occupied)
    occupancy_rate = (occupied / total_spaces * 100) if total_spaces > 0 else 0.0

    image_with_boxes = draw_detections(image, detections)
    image_base64 = image_to_base64(image_with_boxes)

    response = {
        "total_spaces": total_spaces,
        "occupied": occupied,
        "free": free,
        "occupancy_rate": round(occupancy_rate, 1),
        "image_base64": f"data:image/jpeg;base64,{image_base64}",
        "detections": detections,
    }

    return JSONResponse(content=response)


# --- Точка входа ---
if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)