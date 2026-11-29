
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Project directory
project_path = Path(__file__).resolve().parent.parent

# Load trained model
model_path = project_path / "models" / "plant_disease_model.keras"

model = tf.keras.models.load_model(model_path)

# Dataset configuration
dataset_path = (
    project_path / "dataset" / "PlantVillage" / "PlantVillage"
)

selected_classes = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Septoria_leaf_spot"
]

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

# Recreate the same validation/test split used during training
remaining_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    class_names=selected_classes,
    validation_split=0.30,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

total_batches = tf.data.experimental.cardinality(
    remaining_ds
).numpy()

test_batches = total_batches // 2

test_ds = remaining_ds.take(test_batches)

# Normalize test images
normalization_layer = tf.keras.layers.Rescaling(1./255)

test_ds = test_ds.map(
    lambda images, labels: (
        normalization_layer(images), labels
    )
)

# Evaluate model
test_loss, test_accuracy = model.evaluate(test_ds)

print("\nMODEL EVALUATION")
print("-" * 40)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# Generate predictions and collect matching labels
y_true = []
y_pred = []

for images, labels in test_ds:

    predictions = model(images, training=False)

    predicted_classes = tf.argmax(
        predictions, axis=1
    )

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Classification report
print("\nCLASSIFICATION REPORT")
print("-" * 50)

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(selected_classes))),
        target_names=selected_classes,
        zero_division=0
    )
)

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(selected_classes)))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        name.replace("Tomato_", "")
        for name in selected_classes
    ]
)

disp.plot(
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Plant Disease Detection - Confusion Matrix")
plt.tight_layout()

# Save evaluation graph
screenshots_path = project_path / "screenshots"
screenshots_path.mkdir(exist_ok=True)

plt.savefig(
    screenshots_path / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nEvaluation completed successfully!")
