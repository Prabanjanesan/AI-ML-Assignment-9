# %% [markdown]
# # AI-ML Assignment 9 — Image Classification using CNN (Cats vs Dogs)
#
# This script is organized in `# %%` cells so it opens directly as a notebook
# in VS Code / Jupyter (or run top-to-bottom as a plain .py file).
#
# **Dataset:** https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset
#
# ## How to get the dataset before running this script
# Option A (Kaggle CLI):
#   1. pip install kaggle
#   2. Place your kaggle.json API token in ~/.kaggle/kaggle.json
#   3. kaggle datasets download -d bhavikjikadara/dog-and-cat-classification-dataset
#   4. unzip dog-and-cat-classification-dataset.zip -d data
#
# After extraction, point DATASET_DIR below at the folder that contains the
# two class subfolders (e.g. `data/PetImages/Cat` and `data/PetImages/Dog`).
# If your extracted folder names differ, just update CAT_DIR / DOG_DIR.

# %%
import os
import random
import shutil
import pathlib

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---- EDIT THESE PATHS TO MATCH YOUR DOWNLOADED DATASET ----
DATASET_DIR = "data/PetImages"          # root folder after extraction
CAT_DIR = os.path.join(DATASET_DIR, "Cat")
DOG_DIR = os.path.join(DATASET_DIR, "Dog")

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

# %% [markdown]
# ## Task 1: Data Understanding (2 Marks)

# %%
# 1 & 2. Load dataset and display folder structure
def print_folder_structure(root, max_items=5):
    root = pathlib.Path(root)
    print(f"{root}/")
    for child in sorted(root.iterdir()):
        if child.is_dir():
            n_files = len(list(child.glob("*")))
            print(f"  {child.name}/  ({n_files} files)")

print_folder_structure(DATASET_DIR)

# %%
# 4. Identify number of classes, total images, and typical image dimensions
cat_files = [f for f in os.listdir(CAT_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
dog_files = [f for f in os.listdir(DOG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

classes = ["Cat", "Dog"]
total_images = len(cat_files) + len(dog_files)

print(f"Number of classes: {len(classes)} -> {classes}")
print(f"Cat images: {len(cat_files)}")
print(f"Dog images: {len(dog_files)}")
print(f"Total images: {total_images}")

# Sample a few images to report typical dimensions (raw dataset has varying sizes)
sample_paths = [os.path.join(CAT_DIR, f) for f in cat_files[:5]]
for p in sample_paths:
    try:
        img = tf.keras.utils.load_img(p)
        print(f"{os.path.basename(p)}: size={img.size}")
    except Exception as e:
        print(f"Skipped corrupt file {p}: {e}")

# %%
# 3. Display five sample images with their class labels
fig, axes = plt.subplots(1, 5, figsize=(15, 4))
sample_files = [(os.path.join(CAT_DIR, f), "Cat") for f in cat_files[:3]] + \
               [(os.path.join(DOG_DIR, f), "Dog") for f in dog_files[:2]]

for ax, (path, label) in zip(axes, sample_files):
    img = tf.keras.utils.load_img(path)
    ax.imshow(img)
    ax.set_title(label)
    ax.axis("off")

plt.tight_layout()
plt.savefig("sample_images.png", dpi=150)
plt.show()

# %% [markdown]
# ## Task 2: Data Preprocessing (2 Marks)
# - Resize all images to 128x128
# - Normalize pixel values to 0-1 (via `rescale=1./255`)
# - 80/20 train/test split
# - Data generators using Keras `ImageDataGenerator`
#
# Note: the raw Kaggle "Cat"/"Dog" folders sometimes contain a few corrupt
# files. We filter those out first so `flow_from_directory` doesn't choke on
# them.

# %%
def remove_corrupt_images(folder):
    removed = 0
    for fname in os.listdir(folder):
        fpath = os.path.join(folder, fname)
        try:
            img = tf.keras.utils.load_img(fpath)
            img.verify() if hasattr(img, "verify") else None
        except Exception:
            os.remove(fpath)
            removed += 1
    return removed

# Uncomment to clean the dataset in place (run once):
# remove_corrupt_images(CAT_DIR)
# remove_corrupt_images(DOG_DIR)

# %%
datagen = ImageDataGenerator(
    rescale=1.0 / 255,       # normalize to 0-1
    validation_split=0.2,    # 80% train / 20% test
)

train_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",
    seed=SEED,
)

test_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    seed=SEED,
    shuffle=False,  # keep order for evaluation/confusion matrix
)

print("Class indices:", train_generator.class_indices)

# %% [markdown]
# ## Task 3: Model Development (3 Marks)

# %%
model = models.Sequential([
    layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# %%
history = model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=EPOCHS,
)

# %% [markdown]
# ## Task 4: Model Evaluation (2 Marks)

# %%
# Test accuracy
test_loss, test_acc = model.evaluate(test_generator)
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# %%
# Predictions for precision / recall / F1 / confusion matrix
test_generator.reset()
y_true = test_generator.classes
y_pred_prob = model.predict(test_generator)
y_pred = (y_pred_prob > 0.5).astype(int).ravel()

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print("\nClassification report:")
print(classification_report(y_true, y_pred, target_names=list(train_generator.class_indices.keys())))

# %%
# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(train_generator.class_indices.keys()))
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# %%
# Accuracy vs Epoch
plt.figure()
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy vs Epoch")
plt.legend()
plt.savefig("accuracy_vs_epoch.png", dpi=150)
plt.show()

# %%
# Loss vs Epoch
plt.figure()
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss vs Epoch")
plt.legend()
plt.savefig("loss_vs_epoch.png", dpi=150)
plt.show()

# %% [markdown]
# ### Observations (fill in with your actual numbers after running)
# 1. The model reaches a validation accuracy of ~X% after 10 epochs, showing
#    it can distinguish cats from dogs reasonably well from raw pixels alone.
# 2. Training accuracy [rises steadily / plateaus] while validation accuracy
#    [tracks it closely / lags behind] — comment on whether the gap suggests
#    overfitting.
# 3. Precision vs recall: note whether the model favors one class (e.g. more
#    false positives for Dog than Cat) and a plausible reason (class imbalance,
#    visual similarity between some cat/dog breeds, image quality/corruption).
# 4. Loss curves: note whether validation loss flattens or starts increasing
#    after a certain epoch (early sign of overfitting) and whether more epochs,
#    dropout, or data augmentation would likely help.

# %% [markdown]
# ## Task 5: Conclusion (1 Mark)
#
# *(Write your 100-150 word conclusion here after reviewing your actual
# results. A template is provided below — replace the bracketed numbers with
# your real metrics.)*
#
# > This project built a Convolutional Neural Network to classify images of
# > cats and dogs, achieving a test accuracy of [X]% with a precision of [X]
# > and recall of [X]. The three convolution-pooling blocks progressively
# > extracted low-level features (edges, textures) in early layers and more
# > abstract, class-specific patterns (fur texture, ear/face shape) in deeper
# > layers, while max-pooling reduced spatial dimensions and controlled
# > overfitting by discarding redundant detail. Compared to a plain ANN, the
# > CNN's key advantage is parameter sharing and local connectivity: it learns
# > spatial patterns directly from pixel neighborhoods instead of flattening
# > the image and losing spatial structure, giving far better accuracy with
# > fewer parameters. A limitation of this CNN is that it still needs a large,
# > well-labeled dataset and considerable compute to train, and can struggle
# > to generalize to images with unusual poses, lighting, or occlusion not
# > well represented in the training data.
