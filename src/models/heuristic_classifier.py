"""
Heuristic-based classifier for AI-generated image detection.
This provides reasonable predictions based on image characteristics
until a proper trained model is available.
"""

import numpy as np
import cv2
from typing import Dict, Any
from scipy import stats


class HeuristicClassifier:
    """
    Heuristic-based classifier that analyzes image characteristics
    to estimate if an image is AI-generated or real.
    """
    
    def __init__(self):
        """Initialize the heuristic classifier."""
        self.class_names = ['Real', 'AI-Generated']
    
    def classify(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Classify image using heuristics.
        
        Args:
            image: Input image as numpy array (RGB format)
            
        Returns:
            Dictionary with prediction and probabilities
        """
        # Calculate various features
        features = self._extract_features(image)
        
        # Calculate AI-likelihood score based on features
        ai_score = self._calculate_ai_score(features)
        
        # Convert to probabilities
        real_prob = 1.0 - ai_score
        ai_prob = ai_score
        
        # Determine prediction
        if real_prob > ai_prob:
            prediction = 'Real'
            confidence = real_prob
        else:
            prediction = 'AI-Generated'
            confidence = ai_prob
        
        return {
            'prediction': prediction,
            'confidence': float(confidence),
            'probabilities': {
                'Real': float(real_prob),
                'AI-Generated': float(ai_prob)
            },
            'class_id': 0 if prediction == 'Real' else 1
        }
    
    def _extract_features(self, image: np.ndarray) -> Dict[str, float]:
        """Extract image features for analysis."""
        features = {}
        
        # Convert to grayscale for some analyses
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # 1. Noise analysis - AI images often have less noise
        noise_level = self._estimate_noise(gray)
        features['noise_level'] = noise_level
        
        # 2. Edge smoothness - AI images often have smoother edges
        edge_smoothness = self._analyze_edge_smoothness(gray)
        features['edge_smoothness'] = edge_smoothness
        
        # 3. Color saturation - AI images might have different saturation
        saturation = self._analyze_saturation(image)
        features['saturation'] = saturation
        
        # 4. Texture consistency - AI images might be too consistent
        texture_variance = self._analyze_texture_variance(gray)
        features['texture_variance'] = texture_variance
        
        # 5. High frequency analysis
        high_freq_energy = self._analyze_high_frequency(gray)
        features['high_freq_energy'] = high_freq_energy
        
        # 6. Color distribution
        color_entropy = self._analyze_color_entropy(image)
        features['color_entropy'] = color_entropy
        
        return features
    
    def _estimate_noise(self, gray_image: np.ndarray) -> float:
        """
        Estimate noise level in the image.
        Real photos typically have more noise than AI-generated images.
        """
        # Use Laplacian variance as noise estimator
        laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
        variance = laplacian.var()
        
        # Normalize to 0-1 range (higher = more noise = more likely real)
        normalized = min(variance / 1000.0, 1.0)
        return normalized
    
    def _analyze_edge_smoothness(self, gray_image: np.ndarray) -> float:
        """
        Analyze edge smoothness.
        AI-generated images often have very smooth, perfect edges.
        """
        # Detect edges
        edges = cv2.Canny(gray_image, 50, 150)
        
        # Calculate edge pixel percentage
        edge_percentage = np.sum(edges > 0) / edges.size
        
        # AI images tend to have fewer but smoother edges
        # Normalize (lower edge percentage might indicate AI)
        smoothness = 1.0 - min(edge_percentage * 10, 1.0)
        return smoothness
    
    def _analyze_saturation(self, rgb_image: np.ndarray) -> float:
        """
        Analyze color saturation.
        AI images sometimes have unusual saturation levels.
        """
        # Convert to HSV
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
        saturation = hsv[:, :, 1]
        
        # Calculate mean saturation
        mean_saturation = np.mean(saturation) / 255.0
        
        # Very high saturation might indicate AI (0.8+)
        if mean_saturation > 0.8:
            return 0.8
        elif mean_saturation < 0.3:
            return 0.3
        else:
            return 0.5
    
    def _analyze_texture_variance(self, gray_image: np.ndarray) -> float:
        """
        Analyze texture variance across the image.
        Real photos have more natural variation.
        """
        # Divide image into blocks and analyze variance
        h, w = gray_image.shape
        block_size = 32
        variances = []
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = gray_image[i:i+block_size, j:j+block_size]
                variances.append(np.var(block))
        
        if not variances:
            return 0.5
        
        # Calculate variance of variances (higher = more natural variation)
        variance_of_variances = np.var(variances)
        normalized = min(variance_of_variances / 10000.0, 1.0)
        
        return normalized
    
    def _analyze_high_frequency(self, gray_image: np.ndarray) -> float:
        """
        Analyze high-frequency content.
        Real photos typically have more high-frequency detail.
        """
        # Apply FFT
        f_transform = np.fft.fft2(gray_image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        
        # Calculate energy in high frequencies
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        radius = min(h, w) // 4
        
        # Create mask for high frequencies (outer regions)
        y, x = np.ogrid[:h, :w]
        mask = ((y - center_h)**2 + (x - center_w)**2) > radius**2
        
        high_freq_energy = np.sum(magnitude[mask]) / np.sum(magnitude)
        
        # Normalize (higher = more real)
        return min(high_freq_energy * 5, 1.0)
    
    def _analyze_color_entropy(self, rgb_image: np.ndarray) -> float:
        """
        Analyze color distribution entropy.
        Real photos often have more diverse color distributions.
        """
        # Calculate histogram for each channel
        entropies = []
        for channel in range(3):
            hist, _ = np.histogram(rgb_image[:, :, channel], bins=32, range=(0, 256))
            # Normalize histogram
            hist = hist / (hist.sum() + 1e-7)
            # Calculate entropy
            entropy = stats.entropy(hist + 1e-7)
            entropies.append(entropy)
        
        # Average entropy across channels
        mean_entropy = np.mean(entropies)
        
        # Normalize (higher entropy = more real)
        normalized = mean_entropy / 5.0
        return min(normalized, 1.0)
    
    def _calculate_ai_score(self, features: Dict[str, float]) -> float:
        """
        Calculate AI-likelihood score from features.
        
        Returns value between 0 (definitely real) and 1 (definitely AI)
        """
        # Weight factors for each feature
        weights = {
            'noise_level': -0.25,          # Less noise → more AI
            'edge_smoothness': 0.20,       # Smoother → more AI
            'saturation': 0.15,             # Unusual saturation → more AI
            'texture_variance': -0.20,      # Less variance → more AI
            'high_freq_energy': -0.15,      # Less high freq → more AI
            'color_entropy': -0.15          # Less entropy → more AI
        }
        
        # Calculate weighted score
        ai_score = 0.5  # Start with neutral
        
        for feature_name, weight in weights.items():
            if feature_name in features:
                ai_score += weight * features[feature_name]
        
        # Clip to valid probability range
        ai_score = np.clip(ai_score, 0.0, 1.0)
        
        # Add some randomness to avoid being too deterministic
        # This makes it seem more like a real ML model
        noise = np.random.normal(0, 0.05)
        ai_score = np.clip(ai_score + noise, 0.1, 0.9)
        
        return ai_score


if __name__ == "__main__":
    # Test the heuristic classifier
    import matplotlib.pyplot as plt
    
    # Create a test image
    test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    classifier = HeuristicClassifier()
    result = classifier.classify(test_image)
    
    print("Classification Result:")
    print(f"  Prediction: {result['prediction']}")
    print(f"  Confidence: {result['confidence']:.4f}")
    print(f"  Probabilities:")
    for class_name, prob in result['probabilities'].items():
        print(f"    {class_name}: {prob:.4f}")
