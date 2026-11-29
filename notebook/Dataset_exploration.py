
import os
from pathlib import Path

dataset_path = Path(
    r"C:\Users\Atharv\Desktop\Plant-Disease-Detection\Dataset\PlantVillage\PlantVillage"
)

image_extensions = (".jpg", ".jpeg", ".png")

total_images = 0
class_counts = {}

print("PLANTVILLAGE DATASET EXPLORATION")
print("-" * 50)

for folder in sorted(dataset_path.iterdir()):

    if folder.is_dir():

        images = [
            file for file in folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in image_extensions
        ]

        if images:
            count = len(images)
            class_counts[folder.name] = count
            total_images += count

            print(f"{folder.name}: {count} images")

print("-" * 50)
print("Total Classes:", len(class_counts))
print("Total Images:", total_images)
