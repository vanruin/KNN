import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Path to dataset
dataset_path = r"C:\Users\n0body\Desktop\model\archive\Banana Disease Recognition Dataset"

# Initialize storage
X = []  # images
y = []  # labels

# Walk through dataset
for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(root, file)

            # Load and preprocess image
            img = cv2.imread(img_path)
            img = cv2.resize(img, (128, 128))  # resize for uniformity
            X.append(img)

            # Label is the folder name (disease class)
            label = os.path.basename(root)  
            y.append(label)

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Print stats
print("✅ Number of images loaded:", len(X))
print("✅ Number of labels loaded:", len(y))
print("✅ Label mapping:", dict(zip(le.classes_, le.transform(le.classes_))))
