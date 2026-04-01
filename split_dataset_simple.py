import os
import json
import random

DATA_DIR = "dataset/orig_png_dataset"
LABELS_PATH = os.path.join('dataset', "orig_labels.json")
OUTPUT_DIR = "dataset/split"
TRAIN_RATIO = 0.75  # 3/4

if not os.path.exists(os.path.join(OUTPUT_DIR, "train")):
    os.makedirs(os.path.join(OUTPUT_DIR, "train"))
if not os.path.exists(os.path.join(OUTPUT_DIR, "test")):
    os.makedirs(os.path.join(OUTPUT_DIR, "test"))

with open(LABELS_PATH, "r") as f:
    labels = json.load(f)

class_to_files = {}
for img_name, label in labels.items():
    if label not in class_to_files:
        class_to_files[label] = []
    class_to_files[label].append(img_name)

print("Распределение по классам:")
for cls in sorted(class_to_files.keys()):
    print(f"  Класс {cls}: {len(class_to_files[cls])} изображений")

train_files = []
test_files = []

for label in sorted(class_to_files.keys()):
    files = class_to_files[label][:]
    random.shuffle(files)
    n_train = int(len(files) * TRAIN_RATIO)
    train_files.extend(files[:n_train])
    test_files.extend(files[n_train:])

print(f"\nРазделение:")
print(f"  Train: {len(train_files)}")
print(f"  Test:  {len(test_files)}")

def copy_file(src, dst):
    if not os.path.exists(src):
        return
    with open(src, "rb") as fsrc:
        with open(dst, "wb") as fdst:
            fdst.write(fsrc.read())

def copy_files(file_list, subset_name):
    dst_dir = os.path.join(OUTPUT_DIR, subset_name)
    for img_name in file_list:
        # Копируем изображение
        src_img = os.path.join(DATA_DIR, f"{img_name}.png")
        dst_img = os.path.join(dst_dir, f"{img_name}.png")
        copy_file(src_img, dst_img)

        # Копируем маску
        src_mask = os.path.join(DATA_DIR, f"{img_name}_mask.png")
        dst_mask = os.path.join(dst_dir, f"{img_name}_mask.png")
        copy_file(src_mask, dst_mask)

print("\nКопирование train...")
copy_files(train_files, "train")
print("Копирование test...")
copy_files(test_files, "test")

train_labels = {}
test_labels = {}

for name in train_files:
    train_labels[name] = labels[name]
for name in test_files:
    test_labels[name] = labels[name]

with open(os.path.join(OUTPUT_DIR, "train_labels.json"), "w") as f:
    json.dump(train_labels, f, indent=2)
with open(os.path.join(OUTPUT_DIR, "test_labels.json"), "w") as f:
    json.dump(test_labels, f, indent=2)

print("\n✅ Готово!")
print(f"Train: {OUTPUT_DIR}/train/")
print(f"Test:  {OUTPUT_DIR}/test/")