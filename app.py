
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image
from pathlib import Path


# PAGE CONFIGURATION


st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

# LOAD TRAINED MODEL

project_path = Path(__file__).resolve().parent

model_path = (
    project_path / "models" / "plant_disease_model.keras"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(model_path)

model = load_model()


# CLASS NAMES

class_names = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Septoria_leaf_spot"
]


# APPLICATION HEADER

st.title("🌿 Plant Disease Detection")

st.write(
    "An AI-powered application that identifies "
    "tomato plant diseases using leaf images."
)

st.divider()


# IMAGE UPLOAD

st.subheader("Upload a Plant Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)


# IMAGE PREVIEW AND PREDICTION

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Leaf Image",
        use_container_width=True
    )

    if st.button("Predict Disease", type="primary"):

        with st.spinner("Analyzing leaf image..."):

            # Resize image
            resized_image = image.resize((128, 128))

            # Convert to numerical array
            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            # Normalize image
            image_array = image_array / 255.0

            # Add batch dimension
            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # Make prediction
            predictions = model.predict(
                image_array,
                verbose=0
            )

            # Find predicted class
            predicted_index = np.argmax(
                predictions[0]
            )

            predicted_class = class_names[
                predicted_index
            ]

            confidence = (
                predictions[0][predicted_index] * 100
            )

        
        # DISPLAY RESULTS
        
        st.divider()

        st.subheader("Prediction Results")

        if predicted_class == "Tomato_healthy":
            st.success("Plant Status: Healthy 🌱")
        else:
            st.warning("Plant Disease Detected ⚠️")

        st.markdown(
            f"### {predicted_class.replace('_', ' ')}"
        )

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence:.2f}%"
        )

        
        # CLASS PROBABILITIES
        

        st.subheader("Class-wise Probabilities")

        for i, class_name in enumerate(class_names):

            probability = predictions[0][i]

            st.write(
                f"{class_name.replace('_', ' ')}: "
                f"{probability * 100:.2f}%"
            )

            st.progress(float(probability))

        st.caption(
            "Note: Predictions are model estimates, "
            "not a definitive agricultural diagnosis."
        )

else:

    st.info("Please upload a leaf image to begin.")


# FOOTER

st.divider()

st.caption(
    "Plant Disease Detection | CNN | TensorFlow | Streamlit"
)
