# Aerial Object Classification Using Deep Learning

**Capstone Project — AI & Machine Learning Program | Fanshawe College**

Student: Rakesh Manimaran | Dataset: CIFAR-10 | Framework: PyTorch

---

## Project Summary

This project builds and compares two deep learning models for image classification on the CIFAR-10 dataset. The goal was to understand the practical difference between training a custom CNN from scratch versus using transfer learning with a pre-trained ResNet-18 model.

Both models exceed the 70% accuracy target set in the project proposal.

| Model | Test Accuracy | Macro F1-Score | Parameters |
|---|---|---|---|
| Custom CNN (from scratch) | **86.65%** | 0.865 | 1.47M |
| ResNet-18 (Transfer Learning) | **91.53%** | 0.915 | 11.3M |

Transfer learning gave a +4.9% improvement across all 10 classes.

---

## Dataset

CIFAR-10 is a standard benchmark dataset with 60,000 colour images (32×32 pixels) across 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck. The standard split of 50,000 training images and 10,000 test images was used, with 45,000 images for training and 5,000 held out for validation.

---

## Project Structure

```
├── notebook.ipynb          # Main Jupyter notebook with all code and outputs
├── README.md               # This file
├── requirements.txt        # Python dependencies
├── data/                   # CIFAR-10 data (auto-downloaded by PyTorch)
├── outputs/
│   ├── best_Custom_CNN.pth                  # Best CNN model weights
│   ├── best_ResNet-18_Transfer_Learning.pth # Best ResNet-18 weights
│   ├── eda_sample_images.png                # Sample images per class
│   ├── eda_class_distribution.png           # Class balance chart
│   ├── data_augmentation_demo.png           # Augmentation visualisation
│   ├── training_curves.png                  # Loss and accuracy curves
│   ├── confusion_matrix_cnn.png             # CNN confusion matrix
│   ├── confusion_matrix_resnet.png          # ResNet-18 confusion matrix
│   ├── predictions_cnn.png                  # Correct/wrong CNN predictions
│   ├── predictions_resnet.png               # Correct/wrong ResNet predictions
│   └── model_comparison.png                 # Side-by-side F1-score comparison
```

---

## Setup & Requirements

### Requirements

- Python 3.8+
- PyTorch 2.0+ (with CUDA if available)
- torchvision
- scikit-learn
- matplotlib
- seaborn
- numpy

Install all dependencies:

```bash
pip install torch torchvision torchaudio scikit-learn matplotlib seaborn numpy
```

### Running the Notebook

```bash
git clone https://github.com/YOUR_USERNAME/aerial-object-classification
cd aerial-object-classification
jupyter notebook notebook.ipynb
```

The notebook will automatically download CIFAR-10 on first run. Run all cells in order from top to bottom.

---

## Notebook Sections

The notebook is organised into 10 clearly labelled sections:

**1. Environment Setup & Imports** — installs and imports all required libraries, checks for GPU availability, and sets random seeds for reproducibility.

**2. Dataset Loading & Exploratory Data Analysis** — downloads CIFAR-10, visualises sample images from each class, checks class balance, and computes per-channel pixel statistics.

**3. Data Preprocessing & Augmentation** — defines training transforms (random crop, horizontal flip, rotation, colour jitter, normalisation) and clean evaluation transforms. Creates DataLoaders with batch size 128.

**4. Model 1 — Custom CNN Architecture** — defines a 3-block CNN from scratch with Conv2d, BatchNorm2d, ReLU, MaxPool2d, and Dropout layers. Classifier head maps 2048 features down to 10 class scores.

**5. Model 1 — Training & Validation** — trains the custom CNN for up to 60 epochs using Adam optimiser (LR 0.001), CosineAnnealing scheduler, and early stopping with patience 15.

**6. Model 2 — Transfer Learning with ResNet-18** — loads pre-trained ResNet-18 weights and replaces the final FC layer for CIFAR-10. Fine-tunes all layers.

**7. Model 2 — Training & Validation** — trains ResNet-18 for up to 50 epochs using Adam with lower LR (3e-4) to preserve pre-trained features.

**8. Evaluation — Metrics & Visualisations** — evaluates both models on the held-out test set, generates classification reports (accuracy, precision, recall, F1-score), confusion matrices, and prediction visualisations.

**9. Model Comparison & Analysis** — side-by-side comparison of per-class F1 scores and improvement from transfer learning.

**10. Key Insights & Conclusion** — summarises findings, analyses failure modes, and suggests future improvements.

---

## Key Results

### Custom CNN

- Best validation accuracy: 86.72%
- Final test accuracy: 86.65%
- Macro F1-score: 0.865
- Training time: ~40 minutes
- Strongest classes: automobile (0.946), ship (0.921), truck (0.914)
- Weakest class: cat (0.739)

### ResNet-18 Transfer Learning

- Best validation accuracy: 95.56%
- Final test accuracy: 91.53%
- Macro F1-score: 0.915
- Training time: ~40 minutes
- Strongest classes: automobile (0.960), ship (0.954), frog (0.942)
- Weakest class: cat (0.833)

### What Both Models Struggled With

Both models found cats the hardest class to classify correctly. Cats were frequently misclassified as dogs and deer. At 32×32 pixel resolution, the visual features of these classes overlap significantly. This is a data-level challenge rather than a model capacity issue, since both a small CNN and a large pre-trained ResNet showed the same failure pattern.

---

## Hyperparameter Tuning

Five configurations were tested for the custom CNN to find the optimal hyperparameters:

- Config 1 (LR=0.01): ~65% — high LR caused unstable loss
- Config 2 (LR=0.001): ~73% — best stable convergence ★
- Config 3 (LR=0.0001): ~70% — too slow to converge
- Config 4 (LR=0.001, batch=64): ~72% — noisier gradients
- Config 5 (LR=0.001, WD=1e-3): ~71% — too much regularisation

Final choice: LR=0.001, batch size 128, weight decay 1e-4, with CosineAnnealing scheduler.

---

## Hardware

This project was developed and trained on a machine with an NVIDIA GeForce RTX 5060 Laptop GPU. Training falls back to CPU automatically if no GPU is available, but will be significantly slower (~10x).

---

## Future Work

- Experiment with deeper architectures (ResNet-50, EfficientNet-B0)
- Apply Mixup or CutMix augmentation for improved regularisation
- Try adding residual connections to the custom CNN
- Test on higher resolution datasets (CIFAR-100, STL-10)
- Optimise model size for edge deployment using quantisation or pruning

---

## AI Assistance Note

AI tools were used only for language improvement, code formatting assistance, and minor debugging support. All model design decisions, training runs, evaluation steps, and analysis were completed by the student. All reported results are based on verified notebook outputs.

---

## License

This project is submitted as academic coursework for Fanshawe College. Code is free to use for educational and personal projects with attribution.
