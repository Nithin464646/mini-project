# AI Image Classification with TensorFlow CNN

## Summary

I have created a complete Python program that uses TensorFlow and Keras to build and train a Convolutional Neural Network (CNN) model for classifying images as either AI-generated or real.

## Python/TensorFlow Compatibility Note

**Important**: The current Python version (3.13.7) may have compatibility issues with TensorFlow. TensorFlow officially supports Python 3.9-3.12. If you encounter installation or import issues with TensorFlow, consider using a Python version in the supported range.

## Files Created

1. **[src/models/tf_cnn_model.py](src/models/tf_cnn_model.py)** - Main implementation of the CNN model
2. **[predict_image.py](predict_image.py)** - Script to predict whether an image is AI-generated or real
3. **[setup_dataset.py](setup_dataset.py)** - Script to create the required dataset directory structure
4. **[example_usage.py](example_usage.py)** - Example usage of the model
5. **[TF_CNN_README.md](TF_CNN_README.md)** - Detailed documentation for the TensorFlow CNN implementation
6. **[requirements.txt](requirements.txt)** - Updated requirements with TensorFlow dependency

## Model Architecture

The CNN model includes:

- 3 convolutional layers with max pooling
- Dropout layers for regularization
- Flatten and dense layers
- Sigmoid activation for binary classification
- Image size: 128x128 pixels with RGB channels
- Data augmentation for better generalization

## Requirements

The following dependencies have been added to [requirements.txt](requirements.txt):

- `tensorflow>=2.13.0`
- All other required packages (numpy, opencv-python, scikit-learn, matplotlib, etc.)

## Usage Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Dataset Structure

```bash
python setup_dataset.py
```

This creates the required directory structure:
```
dataset/
├── real/     # Place real images here
└── ai/       # Place AI-generated images here
```

### 3. Train the Model

```bash
python -m src.models.tf_cnn_model
```

The model will be saved as `ai_image_classifier.h5` after training.

### 4. Make Predictions

```bash
python predict_image.py path/to/your/image.jpg
```

Or run without arguments and enter the path when prompted:

```bash
python predict_image.py
```

## Features Implemented

✅ Uses TensorFlow and Keras
✅ Image size of 128x128 pixels with RGB channels
✅ Image preprocessing, normalization, and data augmentation
✅ Loads images from "dataset/real" and "dataset/ai" directories
✅ Automatically splits data into training and validation sets
✅ CNN model with 3 convolutional + pooling layers
✅ Dropout layers for regularization
✅ Flatten + Dense layers at the end
✅ Sigmoid activation in the output layer (binary classification)
✅ Compiled with Adam optimizer and binary crossentropy loss
✅ Trains for 10 epochs and displays training/validation accuracy
✅ Visualizes accuracy and loss curves using matplotlib
✅ Function predict_image(path) that classifies images as "AI Generated" or "Real"

## Error Handling

The code includes proper error handling for:
- Missing TensorFlow installation
- Missing dataset directories
- Invalid image paths
- General exceptions during training/prediction

## Compatibility

The implementation is designed to work with Python 3.7+ and TensorFlow 2.x. All code is well-commented for easy understanding and modification.