import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ----------------------------
# Dataset Path
# ----------------------------
DATASET_PATH = "dataset"

CATEGORIES = ["cats", "dogs"]

# ----------------------------
# Image Settings
# ----------------------------
IMG_SIZE = 64

data = []
labels = []

print("Loading images...")

for category in CATEGORIES:
    folder_path = os.path.join(DATASET_PATH, category)
    label = CATEGORIES.index(category)

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        try:
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            data.append(img.flatten())
            labels.append(label)

        except Exception as e:
            print("Error:", img_path)

data = np.array(data)
labels = np.array(labels)

print(f"Total Images Loaded: {len(data)}")

# ----------------------------
# Split Dataset
# ----------------------------
print("Cats:", labels.tolist().count(0))
print("Dogs:", labels.tolist().count(1))
X_train, X_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("Training SVM Model...")

# ----------------------------
# SVM Model
# ----------------------------
model = SVC(
    kernel='linear',
    C=1.0
)

model.fit(X_train, y_train)

# ----------------------------
# Prediction
# ----------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Cat", "Dog"]
))

# ----------------------------
# Confusion Matrix
# ----------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks([0,1], ["Cat","Dog"])
plt.yticks([0,1], ["Cat","Dog"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i,j]),
                 ha='center',
                 va='center')

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ----------------------------
# Show Sample Predictions
# ----------------------------
plt.figure(figsize=(12,8))

for i in range(min(9, len(X_test))):

    plt.subplot(3,3,i+1)

    image = X_test[i].reshape(IMG_SIZE, IMG_SIZE)

    prediction = model.predict([X_test[i]])[0]

    label = "Dog" if prediction == 1 else "Cat"

    plt.imshow(image, cmap='gray')
    plt.title(label)
    plt.axis("off")

plt.tight_layout()
plt.show()