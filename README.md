# Image Classification with Random Forest

This directory contains Jupyter Notebooks that implement a machine learning solution for classifying handwritten digits using the popular **MNIST database**.

---

## Detailed Project Overview

The objective of this challenge is to apply pixel-level machine learning classification techniques to digital images. By training a Random Forest classifier, we predict which digit (0–9) is shown in a given handwritten image.

### 1. The MNIST Dataset
- **Contents**: 70,000 total images of hand-drawn digits `0` to `9` (60,000 for training and 10,000 for testing).
- **Structure**: Each image is grayscale and measures $28 \times 28$ pixels.
- **Flattening**: The images are flattened into a 1-dimensional array of $784$ features (representing the $28 \times 28$ pixels).
- **Pixel Values**: Values range from `0` (white) to `255` (black). 

---

## Challenge Breakdown

The notebooks walk the student through three core programming challenges:

### Challenge 1: Data Ingestion and Normalization
- **Purpose**: Load the compressed `.gz` binary files containing pixel arrays and labels, select a subset of the dataset (to control memory/time consumption), and normalize the pixel values.
- **Function**: `get_data(num_train_images, num_test_images)`
  - **Inputs**: 
    - `num_train_images` (int): Number of training images to extract (typically `5000`).
    - `num_test_images` (int): Number of test images to extract (typically `1000`).
  - **Normalization**: Rescales pixel values from the $[0, 255]$ range to $[0, 1]$ by dividing by `255.0` to speed up and stabilize model optimization.
  - **Outputs**: Returns two tuples of NumPy arrays: `(X_train, y_train), (X_test, y_test)`.

### Challenge 2: Training the Model
- **Purpose**: Train a Random Forest classifier using scikit-learn.
- **Function**: `train_model(X_train, y_train)`
  - **Inputs**: `X_train` (image pixel matrix) and `y_train` (digit labels).
  - **Model Hyperparameters**:
    - `n_estimators = 20` (number of decision trees in the forest).
    - `random_state = 42` (ensures reproducible splits and results).
  - **Outputs**: Returns a fitted `RandomForestClassifier` object.

### Challenge 3: Model Evaluation
- **Purpose**: Evaluate the classifier's performance on unseen test data.
- **Function**: `calculate_accuracy(clf, X_test, y_test)`
  - **Inputs**: Fitted classifier `clf`, test feature matrix `X_test`, and test labels `y_test`.
  - **Outputs**: Returns a `float` representing the classification accuracy (range $[0, 1]$).
- **Function**: `get_class_report(clf, X_test, y_test)`
  - **Outputs**: Returns a text block with classification metrics (Precision, Recall, F1-Score, and Support) for each individual digit class.

---

## Files list

| File Name | Purpose | Details |
| :--- | :--- | :--- |
| [`Image_classification_MCQ_student_version-4473.ipynb`](file:///c:/Users/HP%20/OneDrive/Desktop/Projectssssss/Image%20Classification/Image_classification_MCQ_student_version-4473.ipynb) | Student Assignment | Contains the code challenge templates, function skeletons, and multiple-choice questions to verify calculations. |
| [`Image_classification_MCQ_student_version-x-4473.ipynb`](file:///c:/Users/HP%20/OneDrive/Desktop/Projectssssss/Image%20Classification/Image_classification_MCQ_student_version-x-4473.ipynb) | Backup Version | A secondary draft or copy of the student notebook containing the same structure and coding challenges. |

---

## Getting Started

### Prerequisites
Make sure you have Python installed along with the following libraries:
```bash
pip install numpy matplotlib scikit-learn
```

### Running the Notebooks
1. Place the MNIST dataset files (`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`) in the same folder as the notebooks.
2. Open your terminal in this folder and run:
   ```bash
   jupyter notebook
   ```
3. Open `Image_classification_MCQ_student_version-4473.ipynb` and execute the cells sequentially to build the model, view digits, and generate predictions.
