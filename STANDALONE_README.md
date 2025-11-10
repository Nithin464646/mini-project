# Standalone TensorFlow CNN for AI Image Detection

This is a standalone version of the TensorFlow CNN model that doesn't depend on the project's internal structure.

## Features

- Uses TensorFlow/Keras for deep learning
- Implements a CNN with 3 convolutional layers and pooling
- Includes data augmentation for better generalization
- Provides visualization of training metrics
- Supports image prediction on new images

## Requirements

- Python 3.7 or higher
- TensorFlow 2.x
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

Install requirements:
```bash
pip install tensorflow opencv-python numpy matplotlib scikit-learn
```

## Directory Structure

The model expects the following directory structure:

```
dataset/
├── real/     # Real images (photographs, paintings, etc.)
└── ai/       # AI-generated images (from DALL-E, Midjourney, etc.)
```

## Usage

### 1. Prepare Your Dataset

Place your real images in `dataset/real/` and AI-generated images in `dataset/ai/`.

Supported formats: PNG, JPG, JPEG

### 2. Train the Model

```bash
python tf_cnn_standalone.py
```

The training process includes:
- Loading and preprocessing all images
- Splitting data into training and validation sets
- Applying data augmentation to real images
- Training for 10 epochs (configurable)
- Saving the trained model as `ai_image_classifier.h5`

### 3. Make Predictions

```bash
python predict_standalone.py path/to/your/image.jpg
```

## Model Architecture

The CNN model consists of:

1. Three convolutional layers with max pooling:
   - 32 filters in the first layer
   - 64 filters in the second layer
   - 128 filters in the third layer

2. Dropout layers for regularization

3. Fully connected layers:
   - 128 neurons
   - 64 neurons
   - 1 neuron with sigmoid activation for binary classification

## Training Configuration

- Image size: 128x128 pixels (RGB)
- Batch size: 32
- Epochs: 10 (adjustable in the code)
- Optimizer: Adam
- Loss function: Binary crossentropy
- Metrics: Accuracy

## Customization

You can modify the following parameters in `tf_cnn_standalone.py`:

- `IMAGE_SIZE`: Change input image dimensions
- `BATCH_SIZE`: Adjust batch size for training
- `EPOCHS`: Number of training epochs
- `LEARNING_RATE`: Learning rate for the optimizer
- Data augmentation parameters in `create_data_generators()`

## Results Visualization

The training script automatically generates plots showing:
- Training and validation accuracy
- Training and validation loss

These plots help you understand the model's performance and detect overfitting.

## Troubleshooting

**TensorFlow Import Error**: If you see TensorFlow import errors, try:
```bash
pip install --upgrade tensorflow
```

**No Images Found**: Ensure your images are in the correct directories with supported file extensions (.jpg, .jpeg, .png).

**Training Performance**: If the model isn't performing well, try:
- Increasing the number of epochs
- Adding more diverse training images
- Adjusting the learning rate
- Modifying the model architecture