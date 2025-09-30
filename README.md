# Multi-Architecture Deep Learning for Voice Disorder Classification

Deep learning framework for voice disorder classification using ensemble CNN feature extraction and explainable AI.

## Description

This repository implements a comprehensive pipeline for binary voice classification (Stable vs Unstable) using spectrogram images. The framework combines multiple state-of-the-art CNN architectures for robust feature extraction, trains various machine learning classifiers, and provides explainable AI visualizations through GradCAM and LIME.

### Key Features

- **Multi-Architecture Feature Extraction**: Ensemble features from DenseNet201, ResNet152, and EfficientNet-B7
- **Comprehensive ML Suite**: 8 classifiers including SVM, Random Forest, LightGBM, CatBoost, and more
- **SMOTE Balancing**: Optional synthetic minority oversampling for imbalanced datasets
- **Explainable AI**: GradCAM and LIME visualizations for model interpretability
- **Detailed Analytics**: Confusion matrices, performance comparisons, and classification reports

## Requirements

```bash
torch>=1.9.0
torchvision>=0.10.0
timm>=0.6.0
scikit-learn>=1.0.0
lightgbm>=3.3.0
catboost>=1.0.0
imbalanced-learn>=0.9.0
shap>=0.41.0
lime>=0.2.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
opencv-python>=4.5.0
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/voice-disorder-classification.git
cd voice-disorder-classification

# Install dependencies
pip install -r requirements.txt
```

## Dataset Structure

Organize your dataset in the following structure:

```
dataset/
├── Stable/
│   ├── image1.png
│   ├── image2.png
│   └── ...
└── Unstable/
    ├── image1.png
    ├── image2.png
    └── ...
```

## Usage

### 1. Basic Pipeline (Original Data)

```python
# Update DATA_DIR in the script
DATA_DIR = "/path/to/your/dataset"

# Run the main pipeline
python main_pipeline.py
```

### 2. SMOTE-Balanced Pipeline

```python
# Update paths in the script
DATA_DIR = "/path/to/your/dataset"
SMOTE_SAVE_DIR = "/path/to/save/balanced/data"

# Run SMOTE-first pipeline
python smote_pipeline.py
```

## Pipeline Overview

### Feature Extraction
1. Loads grayscale spectrogram images (224×224)
2. Extracts features using three pre-trained CNNs:
   - DenseNet201: 1,920 features
   - ResNet152: 2,048 features
   - EfficientNet-B7: 2,560 features
3. Concatenates into 6,528-dimensional ensemble features

### Classification
Trains and evaluates 8 classifiers:
- SVM (RBF and Linear kernels)
- Random Forest
- Gradient Boosting
- LightGBM
- CatBoost
- K-Nearest Neighbors
- Logistic Regression

### Explainable AI
- **GradCAM**: Visual heatmaps showing important image regions
- **LIME**: Local interpretable model explanations
- Visualizations for correct and incorrect predictions

## Results

The framework provides:
- Accuracy, Precision, Recall, F1-Score for each classifier
- Confusion matrices for all models
- Performance comparison visualizations
- Detailed classification reports
- XAI explanations for sample predictions

## Key Scripts

- `main_pipeline.py`: Standard classification pipeline
- `smote_pipeline.py`: SMOTE-balanced pipeline with comparison
- `requirements.txt`: Python dependencies

## Performance Notes

- Training typically achieves 80-90% accuracy depending on dataset quality
- SMOTE can improve minority class performance by 2-10%
- Feature extraction takes ~5-10 minutes on GPU for 1000 images
- XAI generation adds ~30 seconds per sample

## Customization

### Add New Architecture
```python
# In MultiArchitectureExtractor class
elif architecture == 'your_model':
    self.backbone = models.your_model(pretrained=pretrained)
    self._modify_your_model()
    self.feature_size = YOUR_FEATURE_SIZE
```

### Modify Classifiers
```python
# In ClassifierSuite class
self.classifiers['Your_Classifier'] = YourClassifier(
    # your parameters
)
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{voice_disorder_classification,
  title={Multi-Architecture Deep Learning for Voice Disorder Classification},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/voice-disorder-classification}
}
```

## License

MIT License - see LICENSE file for details

## Acknowledgments

- Pre-trained models from PyTorch and timm
- SMOTE implementation from imbalanced-learn
- XAI methods from LIME and SHAP libraries

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request with detailed description

## Contact

For questions or issues, please open an issue on GitHub or contact [yousuf15-3220@diu.edu.bd]

## Troubleshooting

**Issue**: CUDA out of memory
- Solution: Reduce batch size or use fewer architectures

**Issue**: SMOTE fails with "k_neighbors too large"
- Solution: Dataset too small or imbalanced; reduce k_neighbors parameter

**Issue**: XAI visualization errors
- Solution: Ensure LIME and SHAP are properly installed with all dependencies
