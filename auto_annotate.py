"""
Скрипт для автоматической разметки изображений и подготовки датасета 
в формате YOLO для задачи детекции автомобилей.

Алгоритм работы:
1. Загружает предобученную модель YOLO.
2. Прогоняет все изображения из исходной папки через модель.
3. Фильтрует предсказания: оставляет только класс 'car' и отсеивает 
   слишком мелкие объекты, которые могут быть шумом.
4. Сохраняет разметку в формате YOLO (нормализованные координаты).
5. Случайным образом разбивает данные на выборки train, val и test.
6. Генерирует файл data.yaml для последующего обучения.
"""

import random
import shutil
from pathlib import Path
from ultralytics import YOLO

# --- Конфигурация ---
# Базовая директория проекта
BASE_DIR = Path(__file__).parent

# Пути к исходным данным и месту сохранения результата
SRC_IMAGES_DIR = BASE_DIR / "dataset_raw"
OUT_DIR = BASE_DIR / "dataset_yolo"

# Путь к весам модели. Если файл не найден, скрипт автоматически 
# загрузит актуальную легковесную модель (yolo11n.pt) для разметки.
WEIGHTS_PATH = BASE_DIR / "weights" / "yolo26n.pt"

# Пороги фильтрации предсказаний
CONF_THRESHOLD = 0.35          # Минимальная уверенность модели (0.0 - 1.0)
MIN_BOX_REL_SIZE = 0.03        # Минимальный размер рамки (3% от ширины/высоты кадра)

# Пропорции разбиения датасета (в сумме дают 1.0)
TRAIN_RATIO = 0.70             # 70% на обучение (~21 фото из 30)
VAL_RATIO = 0.15               # 15% на валидацию (~4-5 фото)
# Остальные 15% автоматически пойдут в тестовую выборку

# Маппинг классов
# В стандартной модели COCO класс 'car' имеет индекс 2.
# Для нашей задачи с одним классом мы переназначаем его в индекс 0.
COCO_CAR_CLASS_ID = 2
TARGET_CLASS_ID = 0

# Поддерживаемые форматы изображений
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    # 1. Проверка наличия исходных данных
    if not SRC_IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Ошибка: Папка '{SRC_IMAGES_DIR}' не найдена.\n"
            "Создайте эту папку и поместите в нее исходные изображения."
        )
    
    image_files = sorted([
        p for p in SRC_IMAGES_DIR.iterdir() 
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ])
    
    if not image_files:
        raise RuntimeError(f"Ошибка: В папке '{SRC_IMAGES_DIR}' не найдено изображений.")

    print(f"Найдено изображений для обработки: {len(image_files)}")

    # 2. Инициализация модели
    if WEIGHTS_PATH.exists():
        print(f"Загружаю локальные веса модели: {WEIGHTS_PATH}")
        model = YOLO(str(WEIGHTS_PATH))
    else:
        print(f"Предупреждение: Файл '{WEIGHTS_PATH}' не найден.")
        print("Загружаю стандартную модель yolo11n.pt для авторазметки...")
        model = YOLO("yolo11n.pt")

    # 3. Генерация разметки для каждого изображения
    annotations = {}
    print("Начинаю процесс авторазметки...")

    for img_path in image_files:
        # verbose=False отключает вывод прогресс-бара для каждого кадра
        results = model.predict(source=str(img_path), conf=CONF_THRESHOLD, verbose=False)
        lines = []

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            # xywhn возвращает [x_center, y_center, width, height] в долях от 0.0 до 1.0
            xywhn = boxes.xywhn.cpu().numpy()

            for cls_id, (xc, yc, w, h) in zip(cls_ids, xywhn):
                # Оставляем только автомобили
                if cls_id != COCO_CAR_CLASS_ID:
                    continue
                
                # Отсеиваем слишком мелкие объекты (шум на горизонте)
                if w < MIN_BOX_REL_SIZE or h < MIN_BOX_REL_SIZE:
                    continue

                # Дополнительная защита от выхода значений за пределы [0.0, 1.0]
                xc = max(0.0, min(1.0, float(xc)))
                yc = max(0.0, min(1.0, float(yc)))
                w = max(0.0, min(1.0, float(w)))
                h = max(0.0, min(1.0, float(h)))

                # Формируем строку в формате YOLO: class x_center y_center width height
                lines.append(f"{TARGET_CLASS_ID} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        annotations[img_path] = lines

    # 4. Разбиение на выборки train / val / test
    # Фиксируем seed для воспроизводимости результата
    rng = random.Random(42)
    shuffled_files = image_files.copy()
    rng.shuffle(shuffled_files)

    n_total = len(shuffled_files)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)

    splits = {
        "train": shuffled_files[:n_train],
        "val": shuffled_files[n_train : n_train + n_val],
        "test": shuffled_files[n_train + n_val :],
    }

    print("Сохраняю изображения и файлы разметки...")
    for split_name, files in splits.items():
        img_out_dir = OUT_DIR / "images" / split_name
        lbl_out_dir = OUT_DIR / "labels" / split_name
        
        # Создаем директории, если их нет
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for img_path in files:
            # Копируем изображение
            shutil.copy2(img_path, img_out_dir / img_path.name)
            
            # Создаем соответствующий txt-файл разметки
            txt_path = lbl_out_dir / f"{img_path.stem}.txt"
            txt_content = "\n".join(annotations[img_path])
            
            # Если объекты найдены, добавляем перенос строки в конец. 
            # Если нет (фоновый кадр), файл останется пустым, что корректно для YOLO.
            if txt_content:
                txt_content += "\n"
                
            txt_path.write_text(txt_content, encoding="utf-8")

        print(f"  Обработано {split_name}: {len(files)} файлов")

    # 5. Генерация конфигурационного файла data.yaml
    data_yaml_path = OUT_DIR / "data.yaml"
    # Используем as_posix() для корректных путей в YAML даже на Windows
    yaml_content = (
        f"path: {OUT_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: car\n"
    )
    data_yaml_path.write_text(yaml_content, encoding="utf-8")
    
    print("\nГотово. Датасет успешно сформирован.")
    print(f"Результаты сохранены в: {OUT_DIR}")
    print(f"Конфигурационный файл: {data_yaml_path}")


if __name__ == "__main__":
    main()