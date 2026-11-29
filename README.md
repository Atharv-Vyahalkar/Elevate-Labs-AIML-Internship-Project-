# Plant Disease Detection Using CNN

## 1. Project Overview

Plant Disease Detection is a deep learning-based image classification project that identifies tomato leaf diseases using Convolutional Neural Networks (CNN).

The system uses leaf images from the PlantVillage dataset to classify tomato leaves into five different categories. A Streamlit web application allows users to upload leaf images and receive model predictions.

## 2. Objectives

- Understand and explore an image classification dataset.
- Perform image preprocessing and normalization.
- Develop a Convolutional Neural Network (CNN).
- Train and evaluate the deep learning model.
- Predict plant diseases from leaf images.
- Develop an interactive web application using Streamlit.

## 3. Dataset

**Dataset:** PlantVillage

**Source:** [PlantVillage Dataset – Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)

The project uses five tomato leaf categories:

| Class | Category | Number of Images |
|---|---|---:|
| 1 | Tomato Bacterial Spot | 2,127 |
| 2 | Tomato Early Blight | 1,000 |
| 3 | Tomato Healthy | 1,591 |
| 4 | Tomato Late Blight | 1,909 |
| 5 | Tomato Septoria Leaf Spot | 1,771 |
| | **Total** | **8,398** |

### Dataset Download and Setup

The PlantVillage dataset is not included in this repository. Download it from
the [PlantVillage Kaggle page](https://www.kaggle.com/datasets/emmarex/plantdisease).

1. Download the PlantVillage ZIP file from Kaggle.
2. Extract the ZIP file.
3. Create a folder named `dataset` in the project root (the directory
   containing `app.py`).
4. Place the extracted `PlantVillage` folder inside `dataset`.
5. Confirm the resulting nested path and class folders match this structure:

   ```text
   Plant-Disease-Detection/
   └── dataset/
       └── PlantVillage/
           └── PlantVillage/
               ├── Tomato_Bacterial_spot/
               ├── Tomato_Early_blight/
               ├── Tomato_healthy/
               ├── Tomato_Late_blight/
               └── Tomato_Septoria_leaf_spot/
   ```

If you extract the dataset somewhere else, update the `dataset_path` variable
in each relevant dataset-dependent Python script (exploration, visualization,
preprocessing, training, evaluation and prediction) to point to your actual
location. For example, a custom Windows path can be written as a raw string:

```python
from pathlib import Path

dataset_path = Path(r"D:\datasets\PlantVillage\PlantVillage")
```

## 4. Technologies Used

- Python
- TensorFlow and Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow
- Streamlit

## 5. Image Preprocessing

The following preprocessing operations were performed:

1. Loaded images from the selected dataset categories.
2. Converted images into RGB format.
3. Resized images to 128 × 128 pixels.
4. Normalized pixel values using a scaling factor of 1/255.
5. Organized images into training, validation and testing datasets.
6. Used a batch size of 32.

## 6. CNN Architecture

A Sequential Convolutional Neural Network was implemented using TensorFlow and Keras.

The architecture consists of:

| Layer | Configuration |
|---|---|
| Input | 128 × 128 × 3 |
| Conv2D | 32 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Conv2D | 64 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Conv2D | 128 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Flatten | Feature vector |
| Dense | 128 neurons, ReLU |
| Output | 5 neurons, Softmax |

**Model configuration:**

- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Evaluation Metric: Accuracy
- Training Epochs: 10

## 7. Model Evaluation

The trained CNN model was evaluated using the test dataset.

**Previously obtained test accuracy: 94.47%**

Evaluation techniques include:

- Accuracy and loss measurement
- Confusion matrix
- Classification report
- Precision
- Recall
- F1-score

The model achieved an overall weighted F1-score of approximately 0.95.

## 8. Streamlit Web Application

A web interface was developed using Streamlit.

### Application Features

- Upload tomato leaf images.
- Display the uploaded image.
- Predict the most likely disease category.
- Display the prediction score.
- Show class-wise prediction scores.

The application uses the trained CNN model saved in Keras format.

### Image asset attribution

The application bundles its visual assets locally. The PlantVillage dataset
is not required to display the hero or Disease Guide images. The source pages
below document each image's creator and license. Images are bundled as
downloaded without further edits by this project; CC BY-SA assets remain
available under their listed licenses.

| Asset | Original source and creator | License and attribution |
|---|---|---|
| `assets/hero_leaf.jpg` | [Tomato Plant Leaves 02](https://commons.wikimedia.org/wiki/File:Tomato_Plant_Leaves_02.jpg), Sabina Bajracharya | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Credit: Sabina Bajracharya, Wikimedia Commons. |
| `assets/disease_guide/bacterial_spot.jpg` | [Bacterial leaf spot on pepper](https://commons.wikimedia.org/wiki/File:Bacterial_leaf_spot_on_pepper.jpg), Netty4299 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Credit is not required; courtesy credit: Netty4299, Wikimedia Commons. This reference shows pepper, an alternate host of bacterial leaf spot. |
| `assets/disease_guide/early_blight.jpg` | [Early blight on tomato leaves](https://commons.wikimedia.org/wiki/File:Early_blight_on_tomato_leaves_(7871930010).jpg), Dwight Sipler | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Credit: Dwight Sipler, Wikimedia Commons. |
| `assets/disease_guide/healthy.jpg` | [Tomato Plant Leaves 02](https://commons.wikimedia.org/wiki/File:Tomato_Plant_Leaves_02.jpg), Sabina Bajracharya | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Credit: Sabina Bajracharya, Wikimedia Commons. |
| `assets/disease_guide/late_blight.jpg` | [Tomato late blight leaf sporulating lesions 1](https://commons.wikimedia.org/wiki/File:Tomato_late_blight_leaf_sporulating_lesions_1_(5816170621).jpg), Scot Nelson | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Credit is not required; courtesy credit: Scot Nelson, Wikimedia Commons. |
| `assets/disease_guide/septoria_leaf_spot.jpg` | [Septoria leaf spot symptoms on tomato leaf](https://commons.wikimedia.org/wiki/File:Septoria_leaf_spot_symptoms_on_tomato_leaf_(Septoria_lycopersici_on_Solanum_lycopersicum_leaf).jpg), MerielGJones | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Credit: MerielGJones, Wikimedia Commons. |

## 9. Project Structure

```text
Plant-Disease-Detection/
│
├── dataset/
│   └── PlantVillage/
│       └── PlantVillage/
│           ├── Tomato_Bacterial_spot/
│           ├── Tomato_Early_blight/
│           ├── Tomato_healthy/
│           ├── Tomato_Late_blight/
│           └── Tomato_Septoria_leaf_spot/
│
├── notebooks/
│   ├── dataset_exploration.py
│   ├── visualize_images.py
│   ├── image_preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict_image.py
│
├── assets/
│   ├── hero_leaf.jpg
│   └── disease_guide/
│       ├── bacterial_spot.jpg
│       ├── early_blight.jpg
│       ├── healthy.jpg
│       ├── late_blight.jpg
│       └── septoria_leaf_spot.jpg
│
├── models/
│   └── plant_disease_model.keras
│
├── screenshots/
│
├── app.py
└── README.md
```

## 10. Installation and Execution

### Prerequisites

- Python
- pip
- Required Python libraries

### Install Dependencies

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn pillow streamlit
```

### Run the Application

Navigate to the project directory and execute:

```bash
python -m streamlit run app.py
```

The application will open in your default web browser.

## 11. Limitations

- The model supports only five tomato leaf categories.
- It performs single-label classification.
- It may produce incorrect predictions on images from outside the training dataset.
- Images containing overlapping disease symptoms may be difficult to classify.
- Softmax scores represent relative model outputs and are not guaranteed real-world disease probabilities.

## 12. Future Scope

- Improve model generalization using diverse leaf images.
- Experiment with data augmentation and regularization.
- Explore transfer learning architectures.
- Expand support to additional crops and diseases.
- Improve prediction reliability for real-world images.

## 13. Conclusion

This project demonstrates the application of deep learning and computer vision for plant disease classification. A CNN model was developed and evaluated using the PlantVillage dataset, achieving a previously measured test accuracy of 94.47%.

The Streamlit application provides an interactive interface for uploading tomato leaf images and viewing disease classification results.

---

**Project developed as part of the Elevate Labs AI/ML Internship.**
