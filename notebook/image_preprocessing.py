
import tensorflow as tf
from pathlib import Path

# Dataset location
dataset_path = Path(
    r"C:\Users\Atharv\Desktop\Plant-Disease-Detection\Dataset\PlantVillage\PlantVillage"
)

# Selected five classes
selected_classes = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Septoria_leaf_spot"
]

# Image configuration
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

# Load 70% training data
train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    class_names=selected_classes,
    validation_split=0.30,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Load remaining 30% data
remaining_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    class_names=selected_classes,
    validation_split=0.30,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Divide remaining data into validation and testing
total_batches = tf.data.experimental.cardinality(
    remaining_ds
).numpy()

test_batches = total_batches // 2

test_ds = remaining_ds.take(test_batches)
val_ds = remaining_ds.skip(test_batches)

# Normalize pixel values from 0-255 to 0-1
normalization_layer = tf.keras.layers.Rescaling(1./255)

train_ds = train_ds.map(
    lambda images, labels: (
        normalization_layer(images), labels
    )
)

val_ds = val_ds.map(
    lambda images, labels: (
        normalization_layer(images), labels
    )
)

test_ds = test_ds.map(
    lambda images, labels: (
        normalization_layer(images), labels
    )
)

# Improve data pipeline performance
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

# Display dataset information
print("\nPREPROCESSING COMPLETED")
print("-" * 40)

print("Image Size:", IMAGE_SIZE)
print("Batch Size:", BATCH_SIZE)
print("Classes:", selected_classes)

print("\nDataset batches:")
print("Training:", tf.data.experimental.cardinality(train_ds).numpy())
print("Validation:", tf.data.experimental.cardinality(val_ds).numpy())
print("Testing:", tf.data.experimental.cardinality(test_ds).numpy())



# Verify preprocessing

for images, labels in train_ds.take(1):

    print("\nIMAGE VERIFICATION")
    print("-" * 40)

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)

    print("Minimum pixel value:", tf.reduce_min(images).numpy())
    print("Maximum pixel value:", tf.reduce_max(images).numpy())

    print("Image data type:", images.dtype)

    print("First image label:", labels[0].numpy())

    print("-" * 40)
