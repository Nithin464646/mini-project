
        # NOTE: This model has been improved with:
        # 1. Better architecture with batch normalization
        # 2. Data augmentation during training
        # 3. Lower learning rate for better convergence
"""
Image classifier for AI-generated image detection.
"""

import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import cv2  # type: ignore
from typing import Dict, Any, Optional, Union, List, Tuple, cast
from pathlib import Path
import json
import pickle

# Try to import TensorFlow
try:
    import tensorflow as tf  # type: ignore
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    tf = None  # type: ignore

from .cnn_models import create_model, get_model_info
from .heuristic_classifier import HeuristicClassifier
from features.feature_extractor import ComprehensiveFeatureExtractor
from utils.preprocessing import preprocess_image


class AIImageClassifier:
    """
    Main classifier for AI-generated image detection.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        model_type: str = 'custom',
        model_config: Optional[Dict[str, Any]] = None,
        device: str = 'auto',
        use_pixel_features: bool = True
    ):
        """
        Initialize the classifier.
        
        Args:
            model_path: Path to saved model weights
            model_type: Type of model to use
            model_config: Model configuration
            device: Device to run on ('cpu', 'cuda', 'auto')
            use_pixel_features: Whether to use pixel-wise features
        """
        self.model_type = model_type
        self.model_config = model_config or {}
        self.use_pixel_features = use_pixel_features
        self.use_heuristic = False  # Flag to use heuristic classifier
        self.use_tensorflow = False  # Flag to use TensorFlow model
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Initialize model
        self.model: Optional[Union[nn.Module, Any]] = None  # type: ignore
        if model_path and Path(model_path).exists():
            # Check if it's a TensorFlow model (HDF5 file)
            if model_path.endswith('.h5') and TF_AVAILABLE:
                self.model = self._load_tensorflow_model(model_path)
                self.use_tensorflow = True
                self.model_path = model_path
                self.heuristic_classifier = None
            else:
                self.model = self._load_model(model_path)
                if self.model is not None:
                    self.model.to(self.device)
                    self.model.eval()
                self.heuristic_classifier = None
        else:
            # No trained model available, use heuristic classifier
            print("No trained model found. Using heuristic-based classifier.")
            print("Note: For accurate results, please train a proper model.")
            self.use_heuristic = True
            self.heuristic_classifier = HeuristicClassifier()
        
        # Initialize feature extractor if needed
        if self.use_pixel_features and model_type == 'hybrid' and not self.use_heuristic:
            self.feature_extractor = ComprehensiveFeatureExtractor()
        else:
            self.feature_extractor = None
        
        # Class names
        self.class_names = ['Real', 'AI-Generated']
        
        # Load model metadata if available
        if model_path:
            self.metadata = self._load_metadata(model_path)
        else:
            self.metadata = {
                'model_type': 'heuristic' if self.use_heuristic else model_type,
                'model_config': self.model_config,
                'class_names': self.class_names
            }
    
    def _load_model(self, model_path: Optional[str]) -> nn.Module:
        """Load the PyTorch model."""
        model = create_model(self.model_type, self.model_config)
        
        if model_path and Path(model_path).exists():
            print(f"Loading PyTorch model from {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            print("PyTorch model loaded successfully")
        else:
            print("No model path provided or file doesn't exist. Using randomly initialized model.")
        
        return model
    
    def _load_tensorflow_model(self, model_path: str):
        """Load TensorFlow model."""
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow is not available")
        
        print(f"Loading TensorFlow model from {model_path}")
        if tf is None:
            raise RuntimeError("TensorFlow is not available")
        model = tf.keras.models.load_model(model_path)
        print("TensorFlow model loaded successfully")
        return model
    
    def _load_metadata(self, model_path: Optional[str]) -> Dict[str, Any]:
        """Load model metadata."""
        if model_path:
            metadata_path = Path(model_path).with_suffix('.json')
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    return json.load(f)
        
        return {
            'model_type': self.model_type,
            'model_config': self.model_config,
            'class_names': self.class_names
        }
    
    def classify(
        self,
        image: Union[str, np.ndarray, Image.Image],
        return_probabilities: bool = True,
        return_features: bool = False
    ) -> Dict[str, Any]:
        """
        Classify an image as real or AI-generated.
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
            return_probabilities: Whether to return class probabilities
            return_features: Whether to return extracted features
            
        Returns:
            Dictionary with classification results
        """
        # Check if model is initialized
        if self.model is None and not self.use_heuristic:
            raise ValueError("Model is not initialized and heuristic mode is not enabled")
        
        # Convert image to numpy array if needed
        if isinstance(image, str):
            image_np = cv2.imread(image)
            if image_np is None:
                raise ValueError(f"Could not read image from path: {image}")
            image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image
        
        # Use heuristic classifier if no trained model
        if self.use_heuristic:
            if self.heuristic_classifier is None:
                raise ValueError("Heuristic classifier is not initialized")
            return self.heuristic_classifier.classify(image_np)
        
        # Use TensorFlow model if available
        if self.use_tensorflow:
            if self.model is None:
                raise ValueError("TensorFlow model is not loaded")
            return self._classify_with_tensorflow(image_np, return_probabilities)
        
        # Otherwise use neural network model
        # Preprocess image
        processed_image = self._preprocess_image(image)
        
        # Extract features if needed
        pixel_features = None
        if self.use_pixel_features and self.model_type == 'hybrid':
            pixel_features = self._extract_pixel_features(image)
        
        # Make prediction
        with torch.no_grad():
            if self.model is None:
                raise ValueError("Model is not initialized")
            if self.model_type == 'hybrid' and pixel_features is not None:
                # Convert pixel features to tensor
                if pixel_features is not None:
                    pixel_features_tensor = torch.tensor(
                        pixel_features, dtype=torch.float32
                    ).unsqueeze(0).to(self.device)
                else:
                    raise ValueError("Pixel features are None")
                
                # Make prediction
                if self.model is not None:
                    logits = self.model(processed_image, pixel_features_tensor)
                else:
                    raise ValueError("Model is not initialized")
            else:
                if self.model is not None:
                    logits = self.model(processed_image)
                else:
                    raise ValueError("Model is not initialized")
            
            # Get probabilities
            # Explicitly type logits as torch.Tensor for type checker
            logits_tensor: torch.Tensor = logits
            probabilities = torch.softmax(logits_tensor, dim=1)
            predicted_class = int(torch.argmax(probabilities, dim=1).item())
            confidence = float(probabilities[0, predicted_class].item())
        
        # Prepare results
        results = {
            'prediction': self.class_names[int(predicted_class)],
            'confidence': confidence,
            'class_id': predicted_class
        }
        
        if return_probabilities:
            results['probabilities'] = {
                class_name: prob.item() 
                for class_name, prob in zip(self.class_names, probabilities[0])
            }
        
        if return_features and self.feature_extractor:
            results['pixel_features'] = pixel_features
        
        return results
    
    def _classify_with_tensorflow(self, image_np: np.ndarray, return_probabilities: bool = True) -> Dict[str, Any]:
        """Classify image using TensorFlow model."""
        # Preprocess image for TensorFlow model
        # Resize to 128x128 (assuming this is what the TensorFlow model expects)
        resized = cv2.resize(image_np, (128, 128))
        if resized is None:
            raise ValueError("Failed to resize image for TensorFlow model")
        
        # Normalize to [0, 1]
        normalized = resized.astype(np.float32) / 255.0
        
        # Add batch dimension
        batched = np.expand_dims(normalized, axis=0)
        
        # Make prediction
        if self.model is None:
            raise ValueError("TensorFlow model is not loaded")
        # Check if model has predict method before calling
        if not hasattr(self.model, 'predict'):
            raise ValueError("Model does not have predict method")
        prediction = self.model.predict(batched, verbose=0)[0]  # type: ignore
        
        # Load calibrated threshold if available
        threshold = 0.5  # Default threshold
        threshold_file = "optimal_threshold.txt"
        if os.path.exists(threshold_file):
            try:
                with open(threshold_file, 'r') as f:
                    threshold = float(f.read().strip())
            except:
                threshold = 0.5  # Fall back to default
        
        # For binary classification, prediction is a single probability value for AI-Generated class
        # prediction = probability of being AI-Generated
        # 1 - prediction = probability of being Real
        
        # Determine class based on threshold
        if prediction > threshold:
            predicted_class = 1  # AI-Generated
            confidence = float(prediction)
        else:
            predicted_class = 0  # Real
            confidence = float(1.0 - prediction)
        
        # Prepare results
        results = {
            'prediction': self.class_names[predicted_class],
            'confidence': float(confidence),
            'class_id': predicted_class
        }
        
        if return_probabilities:
            # Simple and correct: prediction is prob of AI, 1-prediction is prob of Real
            results['probabilities'] = {
                'Real': float(1.0 - prediction),
                'AI-Generated': float(prediction)
            }
        
        return results
    
    def classify_batch(
        self,
        images: List[Union[str, np.ndarray, Image.Image]],
        batch_size: int = 32,
        return_probabilities: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Classify a batch of images.
        
        Args:
            images: List of input images
            batch_size: Batch size for processing
            return_probabilities: Whether to return probabilities
            
        Returns:
            List of classification results
        """
        results = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            batch_results = []
            
            for image in batch:
                result = self.classify(
                    image,
                    return_probabilities=return_probabilities,
                    return_features=False
                )
                batch_results.append(result)
            
            results.extend(batch_results)
        
        return results
    
    def _preprocess_image(self, image: Union[str, np.ndarray, Image.Image]) -> torch.Tensor:
        """Preprocess image for model input."""
        # Convert to numpy array
        if isinstance(image, str):
            img = cv2.imread(image)
            if img is None:
                raise ValueError(f"Could not read image from path: {image}")
            image_array = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # type: ignore  # type: ignore
        elif isinstance(image, Image.Image):
            image_array = np.array(image)
        elif isinstance(image, np.ndarray):
            image_array = image
        else:
            raise ValueError("Unsupported image type")
        
        # Preprocess
        processed = preprocess_image(image_array, target_size=(224, 224))
        
        # Convert HWC to CHW format (Height, Width, Channels -> Channels, Height, Width)
        processed = np.transpose(processed, (2, 0, 1))  # type: ignore
        
        # Convert to tensor
        tensor = torch.tensor(processed, dtype=torch.float32).unsqueeze(0)
        tensor = tensor.to(self.device)
        
        return tensor
    
    def _extract_pixel_features(self, image: Union[str, np.ndarray, Image.Image]) -> List[float]:
        """Extract pixel-wise features."""
        # Convert to numpy array
        if isinstance(image, str):
            image_data = cv2.imread(image)
            if image_data is None:
                raise ValueError(f"Could not read image from path: {image}")
            image_array = cv2.cvtColor(image_data, cv2.COLOR_BGR2RGB)  # type: ignore
        elif isinstance(image, Image.Image):
            image_array = np.array(image)  # type: ignore
        elif isinstance(image, np.ndarray):
            image_array = image
        else:
            raise ValueError("Unsupported image type")
        
        # Extract features
        if self.feature_extractor is None:
            raise ValueError("Feature extractor is not initialized")
        features = self.feature_extractor.extract_all_features(image_array)
        
        # Convert to list of values
        return list(features.values())
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if self.use_heuristic:
            return {
                'model_name': 'Heuristic Classifier',
                'model_type': 'heuristic',
                'total_parameters': 0,
                'trainable_parameters': 0,
                'model_size_mb': 0.0,
                'description': 'Feature-based heuristic classifier (no ML model loaded)',
                'note': 'Using image analysis heuristics. Train a proper model for better accuracy.'
            }
        elif self.use_tensorflow:
            if self.model is None:
                raise ValueError("TensorFlow model is not loaded")
            return {
                'model_name': 'TensorFlow CNN',
                'model_type': 'tensorflow',
                'model_path': self.model_path,
                'description': 'Trained TensorFlow CNN model for AI image detection'
            }
        
        if self.model is None:
            raise ValueError("Model is not initialized")
        info = get_model_info(self.model)
        info.update(self.metadata)
        return info
    
    def save_model(self, save_path: str, include_metadata: bool = True) -> None:
        """
        Save the model and metadata.
        
        Args:
            save_path: Path to save the model
            include_metadata: Whether to save metadata
        """
        save_path_obj = Path(save_path)
        save_path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model
        if self.use_tensorflow:
            if self.model is None:
                raise ValueError("TensorFlow model is not loaded")
            self.model.save(save_path_obj)  # type: ignore
        else:
            if self.model is None:
                raise ValueError("PyTorch model is not loaded")
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'model_type': self.model_type,
                'model_config': self.model_config,
                'class_names': self.class_names
            }, save_path_obj)
        
        # Save metadata
        if include_metadata:
            metadata_path = save_path_obj.with_suffix('.json')
            with open(metadata_path, 'w') as f:
                json.dump(self.metadata, f, indent=2)
        
        print(f"Model saved to {save_path_obj}")
    
    def evaluate_on_dataset(
        self,
        data_loader: torch.utils.data.DataLoader,
        return_predictions: bool = False
    ) -> Dict[str, Any]:
        """
        Evaluate the model on a dataset.
        
        Args:
            data_loader: Data loader for evaluation
            return_predictions: Whether to return individual predictions
            
        Returns:
            Evaluation results
        """
        if self.use_tensorflow or self.use_heuristic:
            raise NotImplementedError("Evaluation only supported for PyTorch models")
        
        if self.model is None:
            raise ValueError("Model is not initialized")
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(data_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Make predictions
                if self.model_type == 'hybrid' and self.feature_extractor:
                    # Extract pixel features for batch
                    pixel_features_list = []
                    for img in images:
                        img_np = img.cpu().numpy().transpose(1, 2, 0)
                        pixel_features = self._extract_pixel_features(img_np)
                        pixel_features_list.append(pixel_features)
                    
                    if pixel_features_list is not None and len(pixel_features_list) > 0:
                        pixel_features_tensor = torch.tensor(
                            pixel_features_list, dtype=torch.float32
                        ).to(self.device)
                    else:
                        raise ValueError("Pixel features list is None or empty")
                    
                    if self.model is None:
                        raise ValueError("Model is not initialized")
                    # Check that model is callable before calling
                    if callable(self.model):
                        logits = self.model(images, pixel_features_tensor)
                    else:
                        raise ValueError("Model is not callable")
                else:
                    if self.model is None:
                        raise ValueError("Model is not initialized")
                    # Check that model is callable before calling
                    if callable(self.model):
                        logits = self.model(images)
                    else:
                        raise ValueError("Model is not callable")
                
                # Get predictions
                # Explicitly convert logits to torch.Tensor for type checker
                logits_tensor = cast(torch.Tensor, logits)
                probabilities = torch.softmax(logits_tensor, dim=1)
                predictions = torch.argmax(probabilities, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='weighted')
        recall = recall_score(all_labels, all_predictions, average='weighted')
        f1 = f1_score(all_labels, all_predictions, average='weighted')
        
        # Calculate AUC
        try:
            auc = roc_auc_score(all_labels, np.array(all_probabilities)[:, 1])
        except:
            auc = 0.0
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'total_samples': len(all_labels)
        }
        
        if return_predictions:
            results['predictions'] = all_predictions
            results['labels'] = all_labels
            results['probabilities'] = all_probabilities
        
        return results


class EnsembleClassifier:
    """
    Ensemble classifier that combines multiple models.
    """
    
    def __init__(
        self,
        model_paths: List[str],
        model_types: List[str],
        model_configs: Optional[List[Dict[str, Any]]] = None,
        weights: Optional[List[float]] = None,
        device: str = 'auto'
    ):
        """
        Initialize ensemble classifier.
        
        Args:
            model_paths: List of model paths
            model_types: List of model types
            model_configs: List of model configurations
            weights: Weights for ensemble voting
            device: Device to run on
        """
        self.model_paths = model_paths
        self.model_types = model_types
        self.model_configs = model_configs or [{}] * len(model_paths)
        self.weights = weights or [1.0] * len(model_paths)
        
        # Normalize weights
        self.weights = np.array(self.weights)
        self.weights = self.weights / np.sum(self.weights)
        
        # Initialize classifiers
        self.classifiers = []
        for i, (path, model_type, config) in enumerate(zip(model_paths, model_types, self.model_configs)):
            classifier = AIImageClassifier(
                model_path=path,
                model_type=model_type,
                model_config=config,
                device=device
            )
            self.classifiers.append(classifier)
        
        self.class_names = self.classifiers[0].class_names
    
    def classify(
        self,
        image: Union[str, np.ndarray, Image.Image],
        return_probabilities: bool = True
    ) -> Dict[str, Any]:
        """
        Classify image using ensemble of models.
        
        Args:
            image: Input image
            return_probabilities: Whether to return probabilities
            
        Returns:
            Ensemble classification results
        """
        # Get predictions from all models
        all_predictions = []
        all_probabilities = []
        
        for classifier in self.classifiers:
            result = classifier.classify(image, return_probabilities=True)
            all_predictions.append(result['class_id'])
            all_probabilities.append(result['probabilities'])
        
        # Weighted voting
        weighted_probs = np.zeros(len(self.class_names))
        for i, (pred, probs) in enumerate(zip(all_predictions, all_probabilities)):
            weight = self.weights[i]
            for j, class_name in enumerate(self.class_names):
                weighted_probs[j] += weight * probs[class_name]
        
        # Final prediction
        predicted_class = np.argmax(weighted_probs)
        confidence = weighted_probs[predicted_class]
        
        results = {
            'prediction': self.class_names[predicted_class],
            'confidence': confidence,
            'class_id': predicted_class
        }
        
        if return_probabilities:
            results['probabilities'] = {
                class_name: prob 
                for class_name, prob in zip(self.class_names, weighted_probs)
            }
        
        return results


def create_classifier(
    model_type: str = 'custom',
    model_path: Optional[str] = None,
    **kwargs
) -> AIImageClassifier:
    """
    Create a classifier instance.
    
    Args:
        model_type: Type of model
        model_path: Path to saved model
        **kwargs: Additional arguments
        
    Returns:
        Classifier instance
    """
    return AIImageClassifier(
        model_path=model_path,
        model_type=model_type,
        **kwargs
    )


if __name__ == "__main__":
    # Example usage
    import numpy as np
    
    # Create a sample image
    sample_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Create classifier
    classifier = create_classifier(model_type='custom')
    
    # Classify image
    result = classifier.classify(sample_image)
    
    print("Classification Result:")
    print(f"  Prediction: {result['prediction']}")
    print(f"  Confidence: {result['confidence']:.4f}")
    print(f"  Probabilities: {result['probabilities']}")
    
    # Get model info
    model_info = classifier.get_model_info()
    print(f"\nModel Info:")
    print(f"  Model: {model_info['model_name']}")
    print(f"  Parameters: {model_info['total_parameters']:,}")
    print(f"  Size: {model_info['model_size_mb']:.2f} MB")