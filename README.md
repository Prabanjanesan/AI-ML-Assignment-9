# Assignment 9 — Image Classification using CNN (Cats vs Dogs)

## Objective
Build and evaluate a Convolutional Neural Network (CNN) that classifies pet
images into two categories — **Cat** and **Dog** — to help an animal welfare
organization automate image sorting.

## Dataset Link
Kaggle: [Cats vs Dogs Classification Dataset](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)

> The dataset is **not** included in this repository (per assignment
> instructions). Download it directly from the Kaggle link above, or via the
> Kaggle CLI:
> ```bash
> kaggle datasets download -d bhavikjikadara/dog-and-cat-classification-dataset
> unzip dog-and-cat-classification-dataset.zip -d data
> ```

## Libraries Used
- TensorFlow / Keras
- NumPy
- Matplotlib
- scikit-learn (precision, recall, F1, confusion matrix)

## Methodology
1. **Data Understanding** — loaded the dataset, inspected the folder
   structure, visualized five sample images, and identified the number of
   classes, image dimensions, and total image count.
2. **Data Preprocessing** — resized all images to 128×128, normalized pixel
   values to the 0–1 range, and used Keras `ImageDataGenerator` with an
   80/20 train/validation split.
3. **Model Development** — built a CNN and trained it for 10 epochs with
   the Adam optimizer and binary crossentropy loss.
4. **Model Evaluation** — computed test accuracy, precision, recall, and
   F1-score; plotted a confusion matrix and accuracy/loss curves over
   epochs.
5. **Conclusion** — summarized findings, the role of convolution/pooling
   layers, and a CNN-vs-ANN comparison.

## CNN Architecture
| Layer | Details |
|---|---|
| Conv2D | 32 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D | 64 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D | 128 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Flatten | — |
| Dense | 128 neurons, ReLU |
| Output | 1 neuron, Sigmoid |

**Compile settings:** Optimizer = Adam, Loss = Binary Crossentropy,
Metric = Accuracy. Trained for 10 epochs.

## Results
*(Fill in after running `Assignment-9.py` on the full dataset)*

| Metric | Value |
|---|---|
| Test Accuracy | TBD |
| Precision | TBD |
| Recall | TBD |
| F1-Score | TBD |

Generated artifacts (produced by the script):
- `sample_images.png` — five labeled sample images
- `confusion_matrix.png`
- `accuracy_vs_epoch.png`
- `loss_vs_epoch.png`

**Observations:**
1. TBD
2. TBD
3. TBD
4. TBD

## Conclusion
*(Add your final 100–150 word conclusion here — a template is included at
the bottom of `Assignment-9.py`.)*

## How to Run
```bash
pip install tensorflow numpy matplotlib scikit-learn
python Assignment-9.py
```
Make sure `DATASET_DIR` in `Assignment-9.py` points to your extracted
dataset folder before running.
