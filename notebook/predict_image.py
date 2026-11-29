
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

# Get project directory
project_path = Path(__file__).resolve().parent.parent

# Load trained model
model_path = project_path / "models" / "plant_disease_model.keras"

model = tf.keras.models.load_model(model_path)

# Class names in the same order used during training
class_names = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Septoria_leaf_spot"
]

# Image path - CHANGE THIS to your image location
image_path = Path(
    r"C:\Users\Atharv\Desktop\Plant-Disease-Detection\Dataset\PlantVillage\PlantVillage\Tomato_healthy"
)

# Select an image from the folder
image_files = [
    file for file in image_path.iterdir()
    if file.is_file()
    and file.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

if not image_files:
    raise FileNotFoundError("No supported images found in the selected folder.")

image_path = image_files[0]

# Load and preprocess image
image = Image.open(image_path).convert("RGB")
resized_image = image.resize((128, 128))

image_array = np.array(resized_image, dtype=np.float32)

# Normalize pixel values
image_array = image_array / 255.0

# Add batch dimension
image_array = np.expand_dims(image_array, axis=0)

# Make prediction
predictions = model.predict(image_array, verbose=0)

# Get predicted class
predicted_index = np.argmax(predictions[0])
predicted_class = class_names[predicted_index]

# Get confidence
confidence = predictions[0][predicted_index] * 100

# Display results
print("\nPLANT DISEASE PREDICTION")
print("-" * 40)

print("Image:", image_path.name)
print("Predicted Disease:", predicted_class)
print(f"Confidence: {confidence:.2f}%")

print("\nClass Probabilities:")

for i, class_name in enumerate(class_names):
    print(f"{class_name}: {predictions[0][i] * 100:.2f}%")

# Display uploaded image and result
plt.imshow(image)
plt.title(
    f"Prediction: {predicted_class}\nConfidence: {confidence:.2f}%"
)
plt.axis("off")
plt.tight_layout()
plt.show()
