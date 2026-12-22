"""
Скрипт оценки точности размеров предсказанных bounding box-ов.

Сравнивает предсказания обученной модели с ручной разметкой (ground truth)
на тестовой выборке и вычисляет:
- MAE (средняя абсолютная ошибка) по ширине рамки в пикселях
- MAE по высоте рамки в пикселях
- Общее количество совпавших объектов (по IoU >= порога)

Сопоставление предсказаний и ground truth выполняется по принципу
максимального IoU: каждое предсказание связывается с GT-объектом,
с которым у него наибольший IoU, при условии IoU >= порога.
"""

import math
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

# --- Конфигурация ---
BASE_DIR = Path(__file__).parent

# Путь к обученным весам (лучшие после дообучения).
# Ultralytics автоматически создаёт подпапку detect/ для задачи детекции.
TRAINED_WEIGHTS = BASE_DIR / "runs" / "detect" / "runs" / "train_cars" / "weights" / "best.pt"

# Пути к тестовой выборке
TEST_IMAGES_DIR = BASE_DIR / "dataset_yolo" / "images" / "test"
TEST_LABELS_DIR = BASE_DIR / "dataset_yolo" / "labels" / "test"

# Порог IoU для сопоставления предсказания с ground truth
IOU_THRESHOLD = 0.5

# Порог уверенности модели при инференсе
CONF_THRESHOLD = 0.25

# Поддерживаемые форматы изображений
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def read_yolo_label(txt_path, img_width, img_height):
    """
    Читает .txt файл в формате YOLO и возвращает список рамок в пикселях.
    Формат строки: class_id x_center y_center width height (нормализованные).
    Возвращает: список кортежей (x1, y1, x2, y2) в пикселях.
    """
    boxes = []
    if not txt_path.exists() or txt_path.stat().st_size == 0:
        return boxes

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            # parts[0] — class_id (у нас всегда 0)
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

            # Перевод нормализованных координат в пиксели
            x1 = (x_center - width / 2) * img_width
            y1 = (y_center - height / 2) * img_height
            x2 = (x_center + width / 2) * img_width
            y2 = (y_center + height / 2) * img_height

            boxes.append((x1, y1, x2, y2))
    return boxes


def compute_iou(box_a, box_b):
    """
    Вычисляет IoU (Intersection over Union) двух рамок.
    box_a, box_b — кортежи (x1, y1, x2, y2).
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0
    return intersection / union


def match_predictions_to_gt(predictions, ground_truth, iou_threshold):
    """
    Сопоставляет предсказания с ground truth по максимальному IoU.
    Возвращает список пар (pred_box, gt_box), где IoU >= порога.
    Каждое GT-предсказание используется не более одного раза.
    """
    used_gt = set()
    matches = []

    # Сортируем предсказания по уверенности (от большей к меньшей)
    sorted_preds = sorted(predictions, key=lambda p: p["conf"], reverse=True)

    for pred in sorted_preds:
        pred_box = pred["box"]
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt_box in enumerate(ground_truth):
            if gt_idx in used_gt:
                continue
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx != -1:
            matches.append((pred_box, ground_truth[best_gt_idx]))
            used_gt.add(best_gt_idx)

    return matches


def main():
    # Проверка наличия файлов
    if not TRAINED_WEIGHTS.exists():
        raise FileNotFoundError(
            f"Не найдены обученные веса: {TRAINED_WEIGHTS}\n"
            "Сначала запустите train_cars.py для обучения модели."
        )
    if not TEST_IMAGES_DIR.exists():
        raise FileNotFoundError(f"Не найдена папка test-изображений: {TEST_IMAGES_DIR}")

    print(f"Загружаю обученную модель: {TRAINED_WEIGHTS}")
    model = YOLO(str(TRAINED_WEIGHTS))

    # Собираем список изображений
    image_files = sorted([
        p for p in TEST_IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ])

    if not image_files:
        raise RuntimeError(f"В папке {TEST_IMAGES_DIR} нет изображений.")

    print(f"Обработка {len(image_files)} тестовых изображений...")

    # Списки для накопления ошибок по всем совпавшим объектам
    width_errors = []
    height_errors = []
    total_matches = 0
    total_gt = 0
    total_pred = 0

    for img_path in image_files:
        # Читаем ground truth
        txt_path = TEST_LABELS_DIR / f"{img_path.stem}.txt"
        with Image.open(img_path) as img:
            img_width, img_height = img.size
        gt_boxes = read_yolo_label(txt_path, img_width, img_height)
        total_gt += len(gt_boxes)

        # Получаем предсказания модели
        results = model.predict(
            source=str(img_path),
            conf=CONF_THRESHOLD,
            verbose=False,
        )

        predictions = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()   # (x1, y1, x2, y2) в пикселях
            confs = boxes.conf.cpu().numpy()
            for box, conf in zip(xyxy, confs):
                predictions.append({"box": tuple(box), "conf": float(conf)})
        total_pred += len(predictions)

        # Сопоставляем и считаем ошибки
        matches = match_predictions_to_gt(predictions, gt_boxes, IOU_THRESHOLD)
        total_matches += len(matches)

        for pred_box, gt_box in matches:
            pred_width = pred_box[2] - pred_box[0]
            pred_height = pred_box[3] - pred_box[1]
            gt_width = gt_box[2] - gt_box[0]
            gt_height = gt_box[3] - gt_box[1]

            width_errors.append(abs(pred_width - gt_width))
            height_errors.append(abs(pred_height - gt_height))

    # Итоговые метрики
    separator = "=" * 60
    print("\n" + separator)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ РАЗМЕРОВ НА ТЕСТОВОЙ ВЫБОРКЕ")
    print(separator)
    print(f"Всего GT-объектов:              {total_gt}")
    print(f"Всего предсказаний:             {total_pred}")
    print(f"Совпавших объектов (IoU>=0.5):  {total_matches}")
    print()

    if len(width_errors) > 0:
        mae_width = sum(width_errors) / len(width_errors)
        mae_height = sum(height_errors) / len(height_errors)
        mae_avg = (mae_width + mae_height) / 2

        print(f"MAE по ширине рамки:          {mae_width:.2f} пикселей")
        print(f"MAE по высоте рамки:          {mae_height:.2f} пикселей")
        print(f"Средняя ошибка (ширина+высота): {mae_avg:.2f} пикселей")
    else:
        print("Совпадений не найдено — MAE не может быть вычислен.")
        print("Возможные причины:")
        print("  - Порог уверенности (conf) слишком высокий")
        print("  - Модель не обучилась на данном датасете")
        print("  - Ground truth пустой на всех тестовых кадрах")

    print(separator)

    # Сохраняем результаты в текстовый файл для отчёта
    results_path = BASE_DIR / "evaluation_results.txt"
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(separator + "\n")
        f.write("РЕЗУЛЬТАТЫ ОЦЕНКИ РАЗМЕРОВ НА ТЕСТОВОЙ ВЫБОРКЕ\n")
        f.write(separator + "\n")
        f.write(f"Всего GT-объектов:              {total_gt}\n")
        f.write(f"Всего предсказаний:             {total_pred}\n")
        f.write(f"Совпавших объектов (IoU>=0.5):  {total_matches}\n\n")
        if len(width_errors) > 0:
            f.write(f"MAE по ширине рамки:          {mae_width:.2f} пикселей\n")
            f.write(f"MAE по высоте рамки:          {mae_height:.2f} пикселей\n")
            f.write(f"Средняя ошибка (ширина+высота): {mae_avg:.2f} пикселей\n")
        else:
            f.write("Совпадений не найдено.\n")
        f.write(separator + "\n")
    print(f"\nРезультаты сохранены в файл: {results_path}")


if __name__ == "__main__":
    main()