# Cats vs Dogs Image Classification using SVM

## Project Overview

This project implements a Support Vector Machine (SVM) classifier to distinguish between cat and dog images.

The images are:
- Loaded from a dataset folder
- Resized to 64x64 pixels
- Converted to grayscale
- Flattened into feature vectors
- Trained using Scikit-learn's SVM algorithm

The model predicts whether an image contains a cat or a dog and displays evaluation metrics and visualizations.

---

## Features

- Image preprocessing using OpenCV
- Binary classification (Cats vs Dogs)
- Support Vector Machine (SVM) model
- Accuracy evaluation
- Classification report
- Confusion matrix visualization
- Sample prediction display

---

## Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib

---

## Project Structure

```text
DOGSANDCATS/
│
├── dogsandcats.py
├── prepare_dataset.py
├── check_dataset.py
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── cats/
│   └── dogs/
│
└── dogs-vs-cats (1)/
    └── train/
        └── train/
```

---

## Dataset

Dataset Source:

https://www.kaggle.com/competitions/dogs-vs-cats/data

The original dataset contains:
- 12,500 Cat Images
- 12,500 Dog Images

For this project, only:
- 100 Cat Images
- 100 Dog Images

are used for faster training and testing.

---

## Preparing Dataset

Run:

```bash
python prepare_dataset.py
```

Expected Output:

```text
Cats copied: 100
Dogs copied: 100
Dataset prepared successfully!
```

---

## Verify Dataset

Run:

```bash
python check_dataset.py
```

Expected Output:

```text
Cats images: 100
Dogs images: 100
```

---

## Running the Project

Run:

```bash
python dogsandcats.py
```

---

## Output

The program displays:

- Total images loaded
- Training progress
- Accuracy score
- Classification report
- Confusion matrix
- Sample image predictions

Example:

```text
Loading images...
Total Images Loaded: 200

Accuracy: 88.50%
```

---

## Machine Learning Algorithm

Support Vector Machine (SVM)

Parameters:

```python
SVC(
    kernel='linear',
    C=1.0
)
```

---

## Future Improvements

- Use larger datasets
- Add color image features
- Use HOG feature extraction
- Implement CNN using TensorFlow/Keras
- Create a GUI for image prediction

---

## Author

Cats vs Dogs Classification using SVM
Developed in Python using Scikit-learn.