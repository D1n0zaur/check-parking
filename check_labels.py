"""
Скрипт для визуальной проверки разметки YOLO.
Отрисовывает bounding box-ы из .txt файлов на исходных изображениях.
"""
import cv2
from pathlib import Path

# Пути
DATASET_DIR = Path("dataset_yolo")
IMAGES_DIR = DATASET_DIR / "images" / "train"
LABELS_DIR = DATASET_DIR / "labels" / "train"
OUTPUT_DIR = Path("check_output")

# Цвет рамки (BGR: синий) и толщина линии
BOX_COLOR = (255, 0, 0)
BOX_THICKNESS = 2

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Проходим по всем изображениям в тестовой выборке
    for img_path in IMAGES_DIR.glob("*.jpg"):
        txt_path = LABELS_DIR / f"{img_path.stem}.txt"
        
        # Читаем изображение
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        img_height, img_width = img.shape[:2]
        
        # Если файл разметки существует и не пустой
        if txt_path.exists() and txt_path.stat().st_size > 0:
            with open(txt_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                
            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                    
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # Переводим нормализованные координаты (0..1) в пиксели
                x1 = int((x_center - width / 2) * img_width)
                y1 = int((y_center - height / 2) * img_height)
                x2 = int((x_center + width / 2) * img_width)
                y2 = int((y_center + height / 2) * img_height)
                
                # Рисуем прямоугольник и подпись класса
                cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)
                cv2.putText(img, f"car", (x1, y1 - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, BOX_COLOR, 1)
        
        # Сохраняем результат
        out_path = OUTPUT_DIR / img_path.name
        cv2.imwrite(str(out_path), img)
        
    print(f"Проверка завершена. Результаты сохранены в папку: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    # Для работы требуется opencv-python. Если его нет, выполните: pip install opencv-python
    main()