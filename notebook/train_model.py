
import tensorflow as tf
from tensorflow.keras import layers, models

# Define CNN model
model = models.Sequential([

    # Input layer
    layers.Input(shape=(128, 128, 3)),

    # Convolution Block 1
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Convolution Block 2
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Convolution Block 3
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Flatten layer
    layers.Flatten(),

    # Fully connected layer
    layers.Dense(128, activation="relu"),

    # Output layer
    layers.Dense(5, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display architecture
model.summary()



from pathlib import Path

# Dataset location
dataset_path = Path(
    r"C:\Users\Atharv\Desktop\Plant-Disease-Detection\Dataset\PlantVillage"
    r"\PlantVillage"
)

# Selected classes
selected_classes = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Septoria_leaf_spot"
]

# Configuration
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

# Load training data
train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    class_names=selected_classes,
    validation_split=0.30,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Load validation data
remaining_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    class_names=selected_classes,
    validation_split=0.30,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Split remaining data into validation and test
total_batches = tf.data.experimental.cardinality(
    remaining_ds
).numpy()

test_batches = total_batches // 2

test_ds = remaining_ds.take(test_batches)
val_ds = remaining_ds.skip(test_batches)

# Normalize images
normalization_layer = layers.Rescaling(1./255)

train_ds = train_ds.map(
    lambda x, y: (normalization_layer(x), y)
)

val_ds = val_ds.map(
    lambda x, y: (normalization_layer(x), y)
)

test_ds = test_ds.map(
    lambda x, y: (normalization_layer(x), y)
)

# Optimize data loading
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

# Train model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)


from pathlib import Path

# Get main project directory
project_path = Path(__file__).resolve().parent.parent

# Create models directory if it doesn't exist
models_path = project_path / "models"
models_path.mkdir(parents=True, exist_ok=True)

# Save trained model
model_path = models_path / "plant_disease_model.keras"

model.save(model_path)

print("Model training completed!")
print("Model saved successfully!")
print("Saved location:", model_path)
