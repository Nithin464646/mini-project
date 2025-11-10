"""
CNN model for AI-generated vs real image classification.

This script creates and trains a CNN model to classify images as either AI-generated or real.
The model uses TensorFlow and Keras with data augmentation and visualization capabilities.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os
import cv2
from typing import Tuple, List, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)

# Constants
IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001

def load_and_preprocess_data(real_dir: str = "dataset/real", 
                           ai_dir: str = "dataset/ai") -> Tuple[np.ndarray, np.ndarray]:
    """
    Load and preprocess images from directories.
    
    Args:
        real_dir: Path to directory containing real images
        ai_dir: Path to directory containing AI-generated images
        
    Returns:
        Tuple of (images, labels) where labels are 0 for real, 1 for AI-generated
    """
    images = []
    labels = []
    
    # Load real images (label 0)
    if os.path.exists(real_dir):
        for filename in os.listdir(real_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(real_dir, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
                    images.append(img)
                    labels.append(0)  # Real images
    
    # Load AI-generated images (label 1)
    if os.path.exists(ai_dir):
        for filename in os.listdir(ai_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(ai_dir, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
                    images.append(img)
                    labels.append(1)  # AI-generated images
    
    if len(images) == 0:
        raise ValueError("No images found in the specified directories.")
    
    # Convert to numpy arrays
    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)
    
    # Normalize pixel values to [0, 1]
    images = images / 255.0
    
    print(f"Loaded {len(images)} images ({np.sum(labels==0)} real, {np.sum(labels==1)} AI-generated)")
    return images, labels

def create_data_generators(X_train: np.ndarray, y_train: np.ndarray, 
                         X_val: np.ndarray, y_val: np.ndarray) -> Tuple[Optional[Any], Optional[Any]]:
    """
    Create data generators with augmentation for training and validation.
    
    Args:
        X_train: Training images
        y_train: Training labels
        X_val: Validation images
        y_val: Validation labels
        
    Returns:
        Tuple of (train_generator, validation_generator)
    """
    try:
        import tensorflow as tf
        from tensorflow import keras
        
        # Data augmentation for training set
        train_datagen = keras.preprocessing.image.ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # Only rescaling for validation set
        val_datagen = keras.preprocessing.image.ImageDataGenerator()
        
        # Create generators
        train_generator = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)
        val_generator = val_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE)
        
        return train_generator, val_generator
    except ImportError:
        print("TensorFlow not available. Cannot create data generators.")
        return None, None

def build_cnn_model(input_shape: Tuple[int, int, int] = (IMAGE_SIZE, IMAGE_SIZE, 3)):
    """
    Build a CNN model for AI image classification.
    
    Args:
        input_shape: Shape of input images (height, width, channels)
        
    Returns:
        Compiled Keras model
    """
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
        
        model = keras.Sequential([
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            layers.MaxPooling2D(2, 2),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D(2, 2),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D(2, 2),
            
            # Regularization with dropout
            layers.Dropout(0.25),
            
            # Flatten and dense layers
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            
            # Output layer for binary classification
            layers.Dense(1, activation='sigmoid')
        ])
        
        # Compile the model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    except ImportError:
        print("TensorFlow not available. Cannot build model.")
        return None

def plot_training_history(history) -> None:
    """
    Plot training and validation accuracy and loss.
    
    Args:
        history: Training history from model.fit()
    """
    try:
        import tensorflow as tf
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot accuracy
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Plot loss
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("TensorFlow not available. Cannot plot training history.")

def predict_image(model, image_path: str) -> str:
    """
    Predict whether an image is AI-generated or real.
    
    Args:
        model: Trained Keras model
        image_path: Path to the image file
        
    Returns:
        Prediction result as string ("AI Generated" or "Real")
    """
    try:
        import tensorflow as tf
        import numpy as np
        import cv2
        
        # Load and preprocess the image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image from {image_path}")
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)  # Add batch dimension
        
        # Make prediction
        prediction = model.predict(img)[0][0]
        
        # Convert to label
        if prediction > 0.5:
            return "AI Generated"
        else:
            return "Real"
    except ImportError:
        return "TensorFlow not available. Cannot make prediction."

def main():
    """
    Main function to train the CNN model.
    """
    try:
        import tensorflow as tf
        from tensorflow import keras
        print(f"TensorFlow version: {tf.__version__}")
    except ImportError:
        print("TensorFlow is required to run this script. Please install it with: pip install tensorflow")
        return
    
    print("Loading and preprocessing data...")
    
    try:
        # Load data
        images, labels = load_and_preprocess_data()
        
        # Split into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            images, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        print(f"Training set: {len(X_train)} images")
        print(f"Validation set: {len(X_val)} images")
        
        # Create data generators
        train_gen, val_gen = create_data_generators(X_train, y_train, X_val, y_val)
        
        # Build model
        print("Building CNN model...")
        model = build_cnn_model()
        
        if model is None:
            return
            
        # Display model architecture
        model.summary()
        
        # Define callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2)
        ]
        
        # Train the model
        print("Training the model...")
        history = model.fit(
            train_gen,
            steps_per_epoch=len(X_train) // BATCH_SIZE,
            epochs=EPOCHS,
            validation_data=val_gen,
            validation_steps=len(X_val) // BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate the model
        print("Evaluating the model...")
        val_loss, val_accuracy = model.evaluate(val_gen, steps=len(X_val) // BATCH_SIZE)
        print(f"Validation Accuracy: {val_accuracy:.4f}")
        
        # Plot training history
        plot_training_history(history)
        
        # Save the model
        model.save("ai_image_classifier.h5")
        print("Model saved as 'ai_image_classifier.h5'")
        
        # Example prediction (if you have an image to test)
        # result = predict_image(model, "path/to/test/image.jpg")
        # print(f"Prediction: {result}")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure you have 'dataset/real' and 'dataset/ai' directories with images.")
    except Exception as e:
        print(f"An error occurred: {e}")

# Simple test function to verify TensorFlow is working
def test_tensorflow():
    """Simple test to verify TensorFlow is working."""
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow version: {tf.__version__}")
        print("✅ TensorFlow is ready for use!")
        return True
    except Exception as e:
        print(f"❌ Error importing TensorFlow: {e}")
        return False

if __name__ == "__main__":
    # Just test TensorFlow for now
    test_tensorflow()