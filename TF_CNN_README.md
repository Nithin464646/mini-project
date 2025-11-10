# TensorFlow CNN for AI Image Detection

This project implements a Convolutional Neural Network (CNN) using TensorFlow and Keras to classify images as either AI-generated or real.

## Features

- Uses TensorFlow/Keras for deep learning
- Implements a CNN with 3 convolutional layers and pooling
- Includes data augmentation for better generalization
- Provides visualization of training metrics
- Supports image prediction on new images

## Requirements

All requirements are listed in [requirements.txt](requirements.txt). To install them:

```bash
pip install -r requirements.txt
```

Note: TensorFlow may have compatibility issues with Python 3.13. Consider using Python 3.9-3.12 for full TensorFlow support.

## Directory Structure

The model expects the following directory structure:

```
dataset/
├── real/     # Real images (photographs, paintings, etc.)
└── ai/       # AI-generated images (from DALL-E, Midjourney, etc.)
```

## Training on All Types of Real Images

To train the model on various types of real images, follow these steps:

### 1. Organize Your Dataset

Place your real images in `dataset/real/` and AI-generated images in `dataset/ai/`. The model can differentiate between:

**Real Image Types:**
- Photographs (portraits, landscapes, events)
- Paintings and artwork
- Scanned documents
- Screenshots
- Medical images
- Satellite/aerial imagery
- Microscopy images
- And other naturally captured images

**AI-Generated Image Types:**
- Images from DALL-E, Midjourney, Stable Diffusion
- AI-enhanced photographs
- Computer-generated graphics
- And other synthetically created images

### 2. Prepare the Dataset

Run the dataset preparation script to organize your images:

```bash
python prepare_dataset.py
```

This script will:
- Create the required directory structure
- Collect images from the existing database
- Generate sample images for testing
- Provide dataset statistics

### 3. Train the Model

```bash
python train_model.py
```

Or directly run:

```bash
python -m src.models.tf_cnn_model
```

The training process includes:
- Loading and preprocessing all images
- Splitting data into training and validation sets
- Applying data augmentation to real images
- Training for 10 epochs (configurable)
- Saving the trained model as `ai_image_classifier.h5`

### 4. Monitor Training Progress

The training script will display:
- Training and validation accuracy
- Training and validation loss
- Progress plots (if matplotlib is available)
- Final model performance metrics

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

## Making Predictions

To classify a new image:

```bash
python predict_image.py path/to/your/image.jpg
```

Or run without arguments and enter the path when prompted:

```bash
python predict_image.py
```

## Customization

You can modify the following parameters in [src/models/tf_cnn_model.py](src/models/tf_cnn_model.py):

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

## Best Practices for Training

1. **Diverse Dataset**: Include various types of real images (photographs, paintings, documents, etc.)
2. **Balanced Dataset**: Maintain roughly equal numbers of real and AI-generated images
3. **Quality Images**: Use high-quality images for better training results
4. **Data Augmentation**: The model applies augmentation to increase dataset variety
5. **Validation**: The model automatically splits data for validation to prevent overfitting

## Troubleshooting

**TensorFlow Import Error**: If you see TensorFlow import errors, it's likely due to Python 3.13 compatibility issues. Consider using Python 3.9-3.12.

**No Images Found**: Ensure your images are in the correct directories with supported file extensions (.jpg, .jpeg, .png).

**Training Performance**: If the model isn't performing well, try:
- Increasing the number of epochs
- Adding more diverse training images
- Adjusting the learning rate
- Modifying the model architecture