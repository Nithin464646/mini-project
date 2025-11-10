# User Guide

## Table of Contents

1. [Getting Started](#getting-started)
2. [Web Interface](#web-interface)
3. [API Usage](#api-usage)
4. [Training Your Own Model](#training-your-own-model)
5. [Troubleshooting](#troubleshooting)
6. [Best Practices](#best-practices)

## Getting Started

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd ai-image-detection
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the web application:**
   ```bash
   python web_app/app.py
   ```

4. **Open your browser and navigate to:**
   ```
   http://localhost:5000
   ```

### Quick Start

1. **Upload an image** using the drag-and-drop area or click "Choose File"
2. **Click "Analyze Image"** to get the classification result
3. **View the results** showing prediction, confidence, and detailed probabilities

## Web Interface

### Main Features

#### 1. Single Image Analysis
- **Upload**: Drag and drop or click to select an image
- **Supported formats**: PNG, JPG, JPEG, GIF, BMP, TIFF
- **File size limit**: 16MB
- **Real-time preview**: See your image before analysis

#### 2. Batch Analysis
- **Multiple files**: Select multiple images at once
- **Progress tracking**: See results for each image
- **Error handling**: Individual file errors don't stop the batch

#### 3. Results Display
- **Prediction**: Real or AI-Generated
- **Confidence**: Percentage confidence in the prediction
- **Probabilities**: Detailed breakdown for both classes
- **Model info**: Information about the detection model

### Interface Elements

#### Upload Area
- Large, intuitive drag-and-drop zone
- Visual feedback when dragging files
- File type and size validation
- Preview of selected image

#### Results Section
- Color-coded prediction badges
- Confidence bar with percentage
- Detailed probability breakdown
- Model information display

#### Navigation
- Smooth scrolling between sections
- Responsive design for all devices
- Dark mode support (automatic)

## API Usage

### Python Example

```python
import requests

# Classify a single image
def classify_image(image_path):
    url = "http://localhost:5000/api/classify"
    with open(image_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(url, files=files)
        return response.json()

# Example usage
result = classify_image("my_image.jpg")
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### JavaScript Example

```javascript
// Classify an image from file input
async function classifyImage(file) {
    const formData = new FormData();
    formData.append('file', file);
    
    const response = await fetch('/api/classify', {
        method: 'POST',
        body: formData
    });
    
    return await response.json();
}

// Usage
const fileInput = document.getElementById('fileInput');
const result = await classifyImage(fileInput.files[0]);
console.log(result);
```

### cURL Example

```bash
# Classify an image
curl -X POST -F "file=@image.jpg" http://localhost:5000/api/classify

# Get model information
curl http://localhost:5000/api/model_info

# Health check
curl http://localhost:5000/api/health
```

## Training Your Own Model

### 1. Prepare Your Dataset

```python
from src.data.dataset import DatasetSplitter

# Organize your dataset
DatasetSplitter.split_dataset(
    data_dir="path/to/your/dataset",
    train_split=0.7,
    val_split=0.15,
    test_split=0.15
)
```

### 2. Train the Model

```python
from src.training.trainer import train_model
from src.data.dataset import create_data_loaders

# Create data loaders
loaders = create_data_loaders(
    data_dir="data/processed",
    batch_size=32,
    image_size=224
)

# Train model
trainer = train_model(
    train_loader=loaders['train'],
    val_loader=loaders['val'],
    model_type='custom',
    training_config={
        'num_epochs': 100,
        'learning_rate': 1e-4,
        'early_stopping_patience': 20
    }
)
```

### 3. K-Fold Cross-Validation

```python
from src.training.kfold_trainer import perform_kfold_cross_validation

# Perform 5-fold cross-validation
kfold_trainer = perform_kfold_cross_validation(
    dataset=your_dataset,
    model_type='custom',
    k_folds=5,
    training_config={
        'num_epochs': 50,
        'learning_rate': 1e-4
    }
)
```

### 4. Evaluate Model Performance

```python
from src.evaluation.metrics import generate_evaluation_report

# Generate comprehensive evaluation report
report = generate_evaluation_report(
    y_true=true_labels,
    y_pred=predictions,
    y_prob=probabilities,
    class_names=['Real', 'AI-Generated'],
    save_dir='evaluation_results'
)
```

### 5. Test Robustness

```python
from src.evaluation.robustness import test_model_robustness

# Test model robustness
tester = test_model_robustness(
    classifier=your_classifier,
    test_loader=test_loader,
    include_tests=['noise', 'blur', 'compression']
)
```

## Troubleshooting

### Common Issues

#### 1. "Model not found" Error
**Problem**: The system can't find a trained model.

**Solutions**:
- Ensure you have a trained model in the `models/` directory
- Check that the model file has a `.pth` extension
- Verify the model path in the configuration

#### 2. "Invalid file type" Error
**Problem**: Uploaded file is not a supported image format.

**Solutions**:
- Use supported formats: PNG, JPG, JPEG, GIF, BMP, TIFF
- Check file extension matches actual content
- Convert unsupported formats using image editing software

#### 3. "File too large" Error
**Problem**: Uploaded file exceeds 16MB limit.

**Solutions**:
- Compress the image using image editing software
- Resize the image to reduce file size
- Use a different image format (e.g., JPEG instead of PNG)

#### 4. Low Classification Accuracy
**Problem**: Model predictions are not accurate.

**Solutions**:
- Retrain with more diverse data
- Increase training epochs
- Adjust model architecture
- Use data augmentation techniques

#### 5. Slow Processing
**Problem**: Image classification takes too long.

**Solutions**:
- Use GPU acceleration if available
- Reduce image resolution
- Use a smaller model architecture
- Implement caching for repeated images

### Performance Optimization

#### 1. GPU Acceleration
```python
# Check if CUDA is available
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

#### 2. Model Optimization
```python
# Use mixed precision training
trainer = ModelTrainer(use_mixed_precision=True)

# Optimize model for inference
model.eval()
model = torch.jit.script(model)  # TorchScript optimization
```

#### 3. Batch Processing
```python
# Process multiple images at once
results = classifier.classify_batch(images, batch_size=32)
```

## Best Practices

### 1. Image Quality
- **High resolution**: Use images with sufficient detail
- **Good lighting**: Well-lit images work better
- **Clear subjects**: Avoid heavily blurred or distorted images
- **Original format**: Use original images when possible

### 2. Model Training
- **Balanced dataset**: Ensure equal representation of real and AI-generated images
- **Data augmentation**: Use various transformations to improve robustness
- **Cross-validation**: Always use k-fold cross-validation for reliable results
- **Regular evaluation**: Monitor performance on validation set

### 3. Production Deployment
- **Model versioning**: Keep track of different model versions
- **Monitoring**: Monitor API performance and accuracy
- **Error handling**: Implement proper error handling and logging
- **Security**: Consider authentication and rate limiting

### 4. Data Privacy
- **Local processing**: Process images locally when possible
- **Data retention**: Don't store uploaded images longer than necessary
- **Encryption**: Use HTTPS for API communication
- **Compliance**: Follow relevant data protection regulations

### 5. Continuous Improvement
- **Feedback loop**: Collect user feedback on predictions
- **Model updates**: Regularly retrain with new data
- **Performance monitoring**: Track accuracy over time
- **A/B testing**: Test different model versions

## Advanced Usage

### Custom Feature Extraction

```python
from src.features.feature_extractor import ComprehensiveFeatureExtractor

# Create custom feature extractor
extractor = ComprehensiveFeatureExtractor(
    include_prnu=True,
    include_ela=True,
    include_lbp=True,
    include_hog=True,
    include_dct=True,
    include_color=True,
    include_noise=True
)

# Extract features
features = extractor.extract_all_features(image)
```

### Ensemble Models

```python
from src.models.classifier import EnsembleClassifier

# Create ensemble classifier
ensemble = EnsembleClassifier(
    model_paths=['model1.pth', 'model2.pth', 'model3.pth'],
    model_types=['custom', 'resnet', 'efficientnet'],
    weights=[0.4, 0.3, 0.3]
)

# Classify with ensemble
result = ensemble.classify(image)
```

### Custom Model Architecture

```python
from src.models.cnn_models import create_model

# Create custom model
model = create_model(
    model_type='custom',
    model_config={
        'input_channels': 3,
        'num_classes': 2,
        'feature_dim': 512,
        'use_attention': True,
        'use_feature_fusion': True
    }
)
```

## Support and Resources

### Documentation
- [API Reference](API_REFERENCE.md)
- [Technical Documentation](TECHNICAL_DOCS.md)
- [Model Architecture](MODEL_ARCHITECTURE.md)

### Community
- GitHub Issues: Report bugs and request features
- Discussions: Ask questions and share experiences
- Contributing: Contribute to the project development

### Updates
- Check the repository for latest updates
- Follow the changelog for version information
- Subscribe to notifications for important updates

## Conclusion

This user guide provides comprehensive information for using the AI-Generated Image Detection system. Whether you're a casual user testing images through the web interface or a developer integrating the API into your application, this guide should help you get started and make the most of the system's capabilities.

For additional support or questions, please refer to the project documentation or create an issue in the repository.
