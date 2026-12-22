"""
Скрипт дообучения детектора YOLO на датасете автомобилей.

Использует предобученные веса yolo26n.pt как стартовую точку
(fine-tuning) и дообучает модель на размеченном датасете cars.
Параметры обучения подобраны под небольшой датасет (~30 изображений)
и запуск на CPU.

После обучения:
- Лучшие веса сохраняются в runs/train_cars/weights/best.pt
- Логи обучения (loss, mAP) — в runs/train_cars/
- Отдельно выводится итоговый mAP50 на тестовой выборке
"""

from pathlib import Path
from ultralytics import YOLO

# --- Конфигурация ---
BASE_DIR = Path(__file__).parent

# Путь к предобученным весам (стартовая точка для дообучения)
PRETRAINED_WEIGHTS = BASE_DIR / "weights" / "yolo26n.pt"

# Путь к конфигу датасета, сгенерированному скриптом auto_annotate.py
DATA_YAML = BASE_DIR / "dataset_yolo" / "data.yaml"

# Параметры обучения — подобраны под маленький датасет и CPU
EPOCHS = 50          # Количество эпох (на 30 картинках больше не нужно)
IMG_SIZE = 640       # Размер входного изображения (стандарт для YOLO)
BATCH_SIZE = 4       # Маленький батч — датасет небольшой, GPU нет
DEVICE = "cpu"       # Обучение на процессоре
PATIENCE = 10        # Ранняя остановка: если 10 эпох нет улучшения — стоп
PROJECT = "runs"     # Директория для сохранения результатов
NAME = "train_cars"  # Имя эксперимента (папка внутри PROJECT)


def main():
    # Проверка наличия файлов
    if not PRETRAINED_WEIGHTS.exists():
        raise FileNotFoundError(
            f"Не найдены предобученные веса: {PRETRAINED_WEIGHTS}\n"
            "Убедитесь, что файл yolo26n.pt лежит в папке weights/"
        )
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Не найден конфиг датасета: {DATA_YAML}\n"
            "Сначала запустите auto_annotate.py для подготовки датасета."
        )

    print(f"Загружаю предобученные веса: {PRETRAINED_WEIGHTS}")
    model = YOLO(str(PRETRAINED_WEIGHTS))

    print("Начинаю дообучение...")
    print(f"  Датасет: {DATA_YAML}")
    print(f"  Эпох: {EPOCHS}, размер изображения: {IMG_SIZE}")
    print(f"  Батч: {BATCH_SIZE}, устройство: {DEVICE}")

    # Запуск обучения
    # Ultralytics автоматически:
    # - перестраивает финальный слой под число классов из data.yaml (у нас 1)
    # - сохраняет лучшие веса по метрике на val
    # - пишет логи в папку PROJECT/NAME
    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        patience=PATIENCE,
        project=str(PROJECT),
        name=NAME,
        plots=True,        # Сохранить графики loss/mAP
        save=True,         # Сохранять чекпоинты
        verbose=True,
    )

    # Итоговая оценка на тестовой выборке
    print("\nОценка модели на тестовой выборке...")
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
    )

    print(f"\nРезультаты на test:")
    print(f"  mAP50:    {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall:    {metrics.box.mr:.4f}")

    # Путь к лучшим весам
    best_weights = Path(PROJECT) / NAME / "weights" / "best.pt"
    if best_weights.exists():
        print(f"\nЛучшие веса сохранены: {best_weights}")
    else:
        print("\nПредупреждение: файл best.pt не найден.")

    return metrics


if __name__ == "__main__":
    main()