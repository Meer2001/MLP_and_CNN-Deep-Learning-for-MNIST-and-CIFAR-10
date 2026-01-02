# DEEP LEARNING FOR MNIST AND CIFAR-10 using MLP and CNN

## PROJECT OVERVIEW

This project evaluates the performance of Multilayer Perceptrons (MLPs) and Convolutional Neural Networks (CNNs) on two widely used image datasets: MNIST and CIFAR-10.
The goal is to compare shallow, medium, and deep MLP architectures against baseline, enhanced, and deeper CNN models, and analyze:
1. The effect of network depth
2. Hyperparameters such as learning rate, batch size, optimizer, and dropout
3. How CNNs improve over MLPs on spatial image data
4. Which models generalize best on each dataset

Models Implemented in the project are:
Part 1: Multilayer Perceptrons (MLPs)
- Shallow MLP (1 hidden layer)
- Medium MLP (3 hidden layers)
- Deep MLP (5 hidden layers)
Part 2: Convolutional Neural Networks (CNNs)
- Baseline CNN (2 conv layers + pooling)
- Enhanced CNN (adds BatchNorm + Dropout)
- Deeper CNN (3+ conv layers with pooling, BN, dropout)

Performance Metrics used in this project are:
- Validation Accuracy
- Test Accuracy
- Training Time
- Standard deviation (for final MLP runs with two seeds)
- Early Stopping Epoch — recorded when triggered

## PROJECT STRUCTURE

```text 
deep-learning-project/
│
├── MachineLearning_Project3_Part1.ipynb # MLP training + tuning notebook
├── MachineLearning_Project3_Part2.ipynb # CNN training + tuning notebook
│
├── data/ # Auto-downloaded MNIST & CIFAR-10 datasets
│
├── README.md # Project documentation (this file)
│
└── REPORT.md # Project Report
│
└── AI_Transcripts # AI Prompts

```

## DATASETS USED

Two datasets have been used in this project:
1. MNIST Dataset:
It contains 60,000 training images and 10,000 test images (28×28) grayscale handwritten digits. Split used in the project: 50,000 for training, 10,000 for validation, and 10,000 for testing.
2. CIFAR-10 Dataset
It contains 50,000 training images and 10,000 test images (32×32) RGB color images that fall into 10 classes. Split used in project: 45,000 for training, 5,000 for validation, and 10,000 for testing.
Both datasets are automatically downloaded by torchvision.

## DEPENDENCIES

This project is built using the following requirements:
- Python 3.8+
- PyTorch 2.0+
- torchvision
- numpy
- pandas
- 
Install all dependencies using:
pip install torch torchvision numpy pandas

## INSTALLATION AND SETUP

1. Download or clone the entire project folder.
2. Ensure dependencies are installed.
3. Open either .ipynb file in Google Colab or Jupyter Notebook.
4. Enable GPU for best performance (recommended).
GPU can be enabled in Google Colab by doing the following: Runtime → Change runtime type → GPU (T4 recommended)
If the GPU is missing, the notebook prints a warning and informs expected CPU runtime.

## HOW TO RUN THE PROJECT

**1. Running Part 1 (MLP):**
Open MachineLearning_Project3_Part1.ipynb and run all cells.
The script automatically performs:
1. Data loading (MNIST & CIFAR-10)
2. 12-configuration random hyperparameter search per architecture
3. Validation accuracy selection
4. Retraining best model for 15 epochs (2 seeds)
5. Test evaluation
6. Final result tables printed in report format
7. Saving result CSVs
Expected GPU runtime: 30–60 minutes
Expected CPU runtime: 3–4 hours

**2. Running Part 2 (CNN):**
Open MachineLearning_Project3_Part2.ipynb and run all cells.
The script automatically:
1. Loads datasets with augmentation for CIFAR-10
2. Performs reduced-grid hyperparameter tuning
3. Trains final CNN model with early stopping
4. Evaluates on test set
5. Prints formatted MNIST and CIFAR-10 tables
6. Shows performance summary

Expected runtime with GPU: 3-4 hours

## STEPS USED IN THIS PROJECT

1. Data Loading & Preprocessing
MNIST normalized to mean 0.1307, std 0.3081 CIFAR-10 normalized to dataset-specific RGB means/stds CIFAR-10 includes random crop + horizontal flip for augmentation Inputs flattened for MLPs and kept as images for CNNs
2. Building and Training Models
MLP architectures: shallow (128), medium (512–256–128), deep (1024→64) CNN architectures: baseline, enhanced (BN+dropout), deeper (3 conv blocks) ReLU used in all hidden layers
3. Hyperparameter Tuning
Hyperparameters tuned:
Learning Rate: {0.01, 0.001, 0.0001} (MLP), {0.001, 0.0001} (CNN) Batch Size: {32, 64, 128} Optimizer: SGD, Adam Dropout: {0.0, 0.2, 0.5}
Validation-based selection ensures best generalization.
4. Final Retraining
Best configuration for each dataset + architecture retrained MLPs trained for 15 epochs with 2 seeds CNNs trained for up to 20 epochs with early stopping
5. Evaluation
Evaluation is done using the following metrics: Validation Accuracy,Test Accuracy (±std for MLP), and Training Time. The Best model is highlighted for MLP and CNN each in MNIST and CIFAR-10.

## FUTURE IMPROVEMENTS
- Add learning curve plots and confusion matrices
- Try modern CNN architectures (ResNet-18, MobileNet-V2)
- Add automated tuning (Optuna / Ray Tune)
- Add regularization like weight decay and label smoothing
- Explore transformer-based vision models (ViT)
