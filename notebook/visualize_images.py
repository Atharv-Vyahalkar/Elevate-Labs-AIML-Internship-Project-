
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import random

# Dataset path
dataset_path = Path(
    r"C:\Users\Atharv\Desktop\Plant-Disease-Detection\Dataset\PlantVillage\PlantVillage"
)

# Selected five classes (exact folder names)
selected_classes = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Septoria_leaf_spot"
]

# Create visualization
fig, axes = plt.subplots(1, 5, figsize=(20, 6))

for i, class_name in enumerate(selected_classes):

    class_path = dataset_path / class_name

    # Find all supported image formats
    images = [
        file for file in class_path.iterdir()
        if file.is_file()
        and file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    if not images:
        print("No images found:", class_name)
        continue

    # Select random image
    image_path = random.choice(images)

    image = Image.open(image_path).convert("RGB")

    axes[i].imshow(image)
    axes[i].set_title(class_name.replace("_", " "))
    axes[i].axis("off")

# Layout
plt.tight_layout()

# Save screenshot
project_path = Path(__file__).resolve().parent.parent
screenshot_path = project_path / "screenshots"

screenshot_path.mkdir(parents=True, exist_ok=True)

plt.savefig(
    screenshot_path / "sample_leaf_images.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Visualization completed successfully!")
