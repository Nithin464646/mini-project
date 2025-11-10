"""
Error Level Analysis (ELA) feature extraction for detecting compression artifacts.
"""

import numpy as np
import cv2
from PIL import Image
import io
from typing import Tuple, Optional, Dict, Any
from scipy import ndimage
from scipy.stats import entropy


class ELAExtractor:
    """
    Extract Error Level Analysis (ELA) features from images.
    ELA helps detect compression artifacts and inconsistencies that can
    distinguish real images from AI-generated ones.
    """
    
    def __init__(self, quality: int = 95):
        """
        Initialize ELA extractor.
        
        Args:
            quality: JPEG quality for recompression (default: 95)
        """
        self.quality = quality
        
    def extract_ela_image(self, image: np.ndarray) -> np.ndarray:
        """
        Extract ELA (Error Level Analysis) image.
        
        Args:
            image: Input image (H, W, C) or (H, W)
            
        Returns:
            ELA image showing compression artifacts
        """
        if len(image.shape) == 3:
            # Convert to PIL Image
            pil_image = Image.fromarray(image)
        else:
            pil_image = Image.fromarray(image, mode='L')
        
        # Save original image to memory with specified quality
        original_buffer = io.BytesIO()
        pil_image.save(original_buffer, format='JPEG', quality=self.quality)
        original_buffer.seek(0)
        
        # Load the recompressed image
        recompressed = Image.open(original_buffer)
        recompressed_array = np.array(recompressed)
        
        # Convert to grayscale if needed
        if len(recompressed_array.shape) == 3:
            recompressed_gray = cv2.cvtColor(recompressed_array, cv2.COLOR_RGB2GRAY)
        else:
            recompressed_gray = recompressed_array
        
        if len(image.shape) == 3:
            original_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            original_gray = image
        
        # Calculate ELA (difference between original and recompressed)
        ela = np.abs(original_gray.astype(np.float32) - recompressed_gray.astype(np.float32))
        
        # Normalize ELA
        ela_normalized = (ela - np.min(ela)) / (np.max(ela) - np.min(ela) + 1e-8)
        
        return ela_normalized
    
    def extract_ela_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract comprehensive ELA features from an image.
        
        Args:
            image: Input image (H, W, C) or (H, W)
            
        Returns:
            Dictionary containing ELA features
        """
        # Extract ELA image
        ela_image = self.extract_ela_image(image)
        
        # Basic statistical features
        features = {
            'ela_mean': np.mean(ela_image),
            'ela_std': np.std(ela_image),
            'ela_var': np.var(ela_image),
            'ela_max': np.max(ela_image),
            'ela_min': np.min(ela_image),
            'ela_median': np.median(ela_image),
        }
        
        # Histogram features
        features.update(self._extract_histogram_features(ela_image))
        
        # Spatial features
        features.update(self._extract_spatial_features(ela_image))
        
        # Frequency domain features
        features.update(self._extract_frequency_features(ela_image))
        
        # Edge and texture features
        features.update(self._extract_edge_texture_features(ela_image))
        
        return features
    
    def _extract_histogram_features(self, ela_image: np.ndarray) -> Dict[str, float]:
        """
        Extract histogram-based features from ELA image.
        """
        # Calculate histogram
        hist, _ = np.histogram(ela_image, bins=256, range=(0, 1))
        hist = hist.astype(np.float32) / np.sum(hist)  # Normalize
        
        features = {
            'ela_hist_entropy': entropy(hist + 1e-10),
            'ela_hist_skewness': self._calculate_skewness(hist),
            'ela_hist_kurtosis': self._calculate_kurtosis(hist),
        }
        
        # Percentile features
        percentiles = [10, 25, 50, 75, 90, 95, 99]
        for p in percentiles:
            features[f'ela_percentile_{p}'] = np.percentile(ela_image, p)
        
        return features
    
    def _extract_spatial_features(self, ela_image: np.ndarray) -> Dict[str, float]:
        """
        Extract spatial correlation features from ELA image.
        """
        features = {}
        
        # Local binary pattern-like features
        features.update(self._extract_lbp_features(ela_image))
        
        # Spatial correlation
        features.update(self._extract_correlation_features(ela_image))
        
        # Local variance
        features.update(self._extract_local_variance_features(ela_image))
        
        return features
    
    def _extract_lbp_features(self, ela_image: np.ndarray) -> Dict[str, float]:
        """
        Extract Local Binary Pattern-like features from ELA image.
        """
        # Convert to uint8 for LBP
        ela_uint8 = (ela_image * 255).astype(np.uint8)
        
        # Calculate LBP
        lbp = self._calculate_lbp(ela_uint8)
        
        # LBP histogram
        lbp_hist, _ = np.histogram(lbp, bins=256, range=(0, 256))
        lbp_hist = lbp_hist.astype(np.float32) / np.sum(lbp_hist)
        
        features = {
            'ela_lbp_mean': np.mean(lbp),
            'ela_lbp_std': np.std(lbp),
            'ela_lbp_entropy': entropy(lbp_hist + 1e-10),
            'ela_lbp_uniformity': np.sum(lbp_hist**2),
        }
        
        return features
    
    def _calculate_lbp(self, image: np.ndarray, radius: int = 1, n_points: int = 8) -> np.ndarray:
        """
        Calculate Local Binary Pattern.
        """
        h, w = image.shape
        lbp = np.zeros((h, w), dtype=np.uint8)
        
        for i in range(radius, h - radius):
            for j in range(radius, w - radius):
                center = image[i, j]
                pattern = 0
                
                for k in range(n_points):
                    angle = 2 * np.pi * k / n_points
                    x = int(i + radius * np.cos(angle))
                    y = int(j + radius * np.sin(angle))
                    
                    if x < h and y < w and image[x, y] >= center:
                        pattern |= (1 << k)
                
                lbp[i, j] = pattern
        
        return lbp
    
    def _extract_correlation_features(self, ela_image: np.ndarray) -> Dict[str, float]:
        """
        Extract spatial correlation features.
        """
        features = {}
        
        # Horizontal correlation
        h_corr = np.corrcoef(ela_image[:-1, :].flatten(), ela_image[1:, :].flatten())[0, 1]
        features['ela_h_correlation'] = h_corr if not np.isnan(h_corr) else 0
        
        # Vertical correlation
        v_corr = np.corrcoef(ela_image[:, :-1].flatten(), ela_image[:, 1:].flatten())[0, 1]
        features['ela_v_correlation'] = v_corr if not np.isnan(v_corr) else 0
        
        # Diagonal correlation
        d_corr = np.corrcoef(ela_image[:-1, :-1].flatten(), ela_image[1:, 1:].flatten())[0, 1]
        features['ela_d_correlation'] = d_corr if not np.isnan(d_corr) else 0
        
        return features
    
    def _extract_local_variance_features(self, ela_image: np.ndarray) -> Dict[str, float]:
        """
        Extract local variance features.
        """
        # Calculate local variance using different kernel sizes
        kernel_sizes = [3, 5, 7]
        features = {}
        
        for ksize in kernel_sizes:
            kernel = np.ones((ksize, ksize), np.float32) / (ksize * ksize)
            
            # Local mean
            local_mean = cv2.filter2D(ela_image, -1, kernel)
            
            # Local variance
            local_var = cv2.filter2D(ela_image**2, -1, kernel) - local_mean**2
            
            features[f'ela_local_var_{ksize}_mean'] = np.mean(local_var)
            features[f'ela_local_var_{ksize}_std'] = np.std(local_var)
            features[f'ela_local_var_{ksize}_max'] = np.max(local_var)
        
        return features
    
    def _extract_frequency_features(self, ela_image: np.ndarray) -> Dict[str, float]:
        """
        Extract frequency domain features from ELA image.
        """
        # 2D FFT
        fft = np.fft.fft2(ela_image)
        fft_shifted = np.fft.fftshift(fft)
        magnitude = np.abs(fft_shifted)
        
        # Frequency features
        features = {
            'ela_fft_mean': np.mean(magnitude),
            'ela_fft_std': np.std(magnitude),
            'ela_fft_energy': np.sum(magnitude**2),
            'ela_fft_entropy': entropy(magnitude.flatten() + 1e-10),
        }
        
        # High frequency energy
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        
        # Define frequency bands
        low_freq = magnitude[center_h-10:center_h+10, center_w-10:center_w+10]
        high_freq = magnitude.copy()
        high_freq[center_h-20:center_h+20, center_w-20:center_w+20] = 0
        
        features['ela_low_freq_energy'] = np.sum(low_freq**2)
        features['ela_high_freq_energy'] = np.sum(high_freq**2)
        features['ela_freq_ratio'] = features['ela_high_freq_energy'] / (features['ela_low_freq_energy'] + 1e-10)
        
        return features
    
    def _extract_edge_texture_features(self, ela_image: np.ndarray) -> Dict[str, float]:
        """
        Extract edge and texture features from ELA image.
        """
        features = {}
        
        # Edge detection
        edges = cv2.Canny((ela_image * 255).astype(np.uint8), 50, 150)
        
        features['ela_edge_density'] = np.sum(edges > 0) / edges.size
        features['ela_edge_mean'] = np.mean(edges)
        
        # Texture features using Gabor filters
        features.update(self._extract_gabor_features(ela_image))
        
        # Gradient features
        features.update(self._extract_gradient_features(ela_image))
        
        return features
    
    def _extract_gabor_features(self, ela_image: np.ndarray) -> Dict[str, float]:
        """
        Extract Gabor filter features.
        """
        features = {}
        
        # Gabor filter parameters
        frequencies = [0.1, 0.3, 0.5]
        orientations = [0, 45, 90, 135]
        
        for freq in frequencies:
            for orient in orientations:
                # Create Gabor kernel
                kernel = cv2.getGaborKernel((21, 21), 5, np.radians(orient), 2*np.pi*freq, 0.5, 0, ktype=cv2.CV_32F)
                
                # Apply filter
                filtered = cv2.filter2D(ela_image, cv2.CV_8UC3, kernel)
                
                features[f'ela_gabor_{freq}_{orient}_mean'] = np.mean(filtered)
                features[f'ela_gabor_{freq}_{orient}_std'] = np.std(filtered)
        
        return features
    
    def _extract_gradient_features(self, ela_image: np.ndarray) -> Dict[str, float]:
        """
        Extract gradient-based features.
        """
        # Calculate gradients
        grad_x = cv2.Sobel(ela_image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(ela_image, cv2.CV_64F, 0, 1, ksize=3)
        
        # Gradient magnitude and direction
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        direction = np.arctan2(grad_y, grad_x)
        
        features = {
            'ela_grad_magnitude_mean': np.mean(magnitude),
            'ela_grad_magnitude_std': np.std(magnitude),
            'ela_grad_direction_mean': np.mean(direction),
            'ela_grad_direction_std': np.std(direction),
        }
        
        return features
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 3)
    
    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 4) - 3
    
    def detect_compression_artifacts(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect compression artifacts and inconsistencies.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with artifact detection results
        """
        ela_image = self.extract_ela_image(image)
        
        # Threshold for artifact detection
        threshold = np.mean(ela_image) + 2 * np.std(ela_image)
        
        # Find high-error regions
        artifact_regions = ela_image > threshold
        
        # Calculate artifact statistics
        artifact_ratio = np.sum(artifact_regions) / artifact_regions.size
        
        # Spatial distribution of artifacts
        artifact_density = self._calculate_artifact_density(artifact_regions)
        
        return {
            'artifact_ratio': artifact_ratio,
            'artifact_density': artifact_density,
            'has_artifacts': artifact_ratio > 0.05,  # Threshold for artifact detection
            'artifact_severity': self._calculate_artifact_severity(ela_image)
        }
    
    def _calculate_artifact_density(self, artifact_regions: np.ndarray) -> float:
        """
        Calculate spatial density of artifacts.
        """
        # Divide image into blocks and calculate artifact density per block
        h, w = artifact_regions.shape
        block_size = 32
        
        densities = []
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = artifact_regions[i:i+block_size, j:j+block_size]
                density = np.sum(block) / block.size
                densities.append(density)
        
        return np.std(densities)  # Standard deviation of block densities
    
    def _calculate_artifact_severity(self, ela_image: np.ndarray) -> float:
        """
        Calculate severity of compression artifacts.
        """
        # High ELA values indicate severe artifacts
        high_ela = ela_image > np.percentile(ela_image, 95)
        severity = np.mean(ela_image[high_ela]) if np.any(high_ela) else 0
        
        return severity


def extract_ela_features_batch(images: list, extractor: Optional[ELAExtractor] = None) -> list:
    """
    Extract ELA features from a batch of images.
    
    Args:
        images: List of images
        extractor: ELA extractor instance
        
    Returns:
        List of feature dictionaries
    """
    if extractor is None:
        extractor = ELAExtractor()
    
    features_list = []
    for img in images:
        features = extractor.extract_ela_features(img)
        features_list.append(features)
    
    return features_list


if __name__ == "__main__":
    # Example usage
    import matplotlib.pyplot as plt
    
    # Create sample image
    sample_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Extract ELA features
    extractor = ELAExtractor()
    features = extractor.extract_ela_features(sample_image)
    
    print("ELA Features:")
    for key, value in features.items():
        print(f"  {key}: {value:.4f}")
    
    # Extract ELA image
    ela_image = extractor.extract_ela_image(sample_image)
    
    print(f"\nELA image shape: {ela_image.shape}")
    print(f"ELA image range: [{np.min(ela_image):.4f}, {np.max(ela_image):.4f}]")
    
    # Detect artifacts
    artifacts = extractor.detect_compression_artifacts(sample_image)
    print(f"\nArtifact Detection:")
    for key, value in artifacts.items():
        print(f"  {key}: {value}")
