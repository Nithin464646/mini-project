"""
Comprehensive feature extraction module combining all pixel-wise features.
"""

import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple, Union
import torch
from pathlib import Path

from .prnu_extractor import PRNUExtractor
from .ela_extractor import ELAExtractor


class ComprehensiveFeatureExtractor:
    """
    Comprehensive feature extractor that combines multiple pixel-wise analysis methods.
    """
    
    def __init__(
        self,
        include_prnu: bool = True,
        include_ela: bool = True,
        include_lbp: bool = True,
        include_hog: bool = True,
        include_dct: bool = True,
        include_color: bool = True,
        include_noise: bool = True
    ):
        """
        Initialize comprehensive feature extractor.
        
        Args:
            include_prnu: Include PRNU features
            include_ela: Include ELA features
            include_lbp: Include Local Binary Pattern features
            include_hog: Include Histogram of Oriented Gradients
            include_dct: Include DCT coefficient features
            include_color: Include color space analysis
            include_noise: Include noise residual features
        """
        self.include_prnu = include_prnu
        self.include_ela = include_ela
        self.include_lbp = include_lbp
        self.include_hog = include_hog
        self.include_dct = include_dct
        self.include_color = include_color
        self.include_noise = include_noise
        
        # Initialize extractors
        if self.include_prnu:
            self.prnu_extractor = PRNUExtractor()
        
        if self.include_ela:
            self.ela_extractor = ELAExtractor()
    
    def extract_all_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract all configured features from an image.
        
        Args:
            image: Input image (H, W, C) or (H, W)
            
        Returns:
            Dictionary containing all extracted features
        """
        features = {}
        
        # PRNU features
        if self.include_prnu:
            prnu_features = self.prnu_extractor.extract_prnu_features(image)
            features.update(prnu_features)
        
        # ELA features
        if self.include_ela:
            ela_features = self.ela_extractor.extract_ela_features(image)
            features.update(ela_features)
        
        # LBP features
        if self.include_lbp:
            lbp_features = self._extract_lbp_features(image)
            features.update(lbp_features)
        
        # HOG features
        if self.include_hog:
            hog_features = self._extract_hog_features(image)
            features.update(hog_features)
        
        # DCT features
        if self.include_dct:
            dct_features = self._extract_dct_features(image)
            features.update(dct_features)
        
        # Color features
        if self.include_color:
            color_features = self._extract_color_features(image)
            features.update(color_features)
        
        # Noise features
        if self.include_noise:
            noise_features = self._extract_noise_features(image)
            features.update(noise_features)
        
        return features
    
    def _extract_lbp_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract Local Binary Pattern features.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Calculate LBP
        lbp = self._calculate_lbp(gray)
        
        # LBP histogram
        hist, _ = np.histogram(lbp, bins=256, range=(0, 256))
        hist = hist.astype(np.float32) / np.sum(hist)
        
        features = {
            'lbp_mean': np.mean(lbp),
            'lbp_std': np.std(lbp),
            'lbp_entropy': self._calculate_entropy(hist),
            'lbp_uniformity': np.sum(hist**2),
            'lbp_contrast': self._calculate_lbp_contrast(lbp),
        }
        
        # Uniform LBP features
        uniform_lbp = self._calculate_uniform_lbp(gray)
        uniform_hist, _ = np.histogram(uniform_lbp, bins=59, range=(0, 59))
        uniform_hist = uniform_hist.astype(np.float32) / np.sum(uniform_hist)
        
        features.update({
            'uniform_lbp_entropy': self._calculate_entropy(uniform_hist),
            'uniform_lbp_uniformity': np.sum(uniform_hist**2),
        })
        
        return features
    
    def _calculate_lbp(self, image: np.ndarray, radius: int = 1, n_points: int = 8) -> np.ndarray:
        """Calculate Local Binary Pattern."""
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
    
    def _calculate_uniform_lbp(self, image: np.ndarray, radius: int = 1, n_points: int = 8) -> np.ndarray:
        """Calculate uniform Local Binary Pattern."""
        h, w = image.shape
        uniform_lbp = np.zeros((h, w), dtype=np.uint8)
        
        # Precompute uniform patterns
        uniform_patterns = self._get_uniform_patterns(n_points)
        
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
                
                # Check if pattern is uniform
                if pattern in uniform_patterns:
                    uniform_lbp[i, j] = uniform_patterns[pattern]
                else:
                    uniform_lbp[i, j] = 58  # Non-uniform pattern
        
        return uniform_lbp
    
    def _get_uniform_patterns(self, n_points: int) -> Dict[int, int]:
        """Get mapping of uniform LBP patterns."""
        uniform_patterns = {}
        pattern_id = 0
        
        for pattern in range(2**n_points):
            # Count transitions
            transitions = 0
            for i in range(n_points):
                if ((pattern >> i) & 1) != ((pattern >> ((i + 1) % n_points)) & 1):
                    transitions += 1
            
            if transitions <= 2:
                uniform_patterns[pattern] = pattern_id
                pattern_id += 1
        
        return uniform_patterns
    
    def _calculate_lbp_contrast(self, lbp: np.ndarray) -> float:
        """Calculate LBP contrast."""
        # Calculate local contrast
        contrast = np.zeros_like(lbp, dtype=np.float32)
        
        for i in range(1, lbp.shape[0] - 1):
            for j in range(1, lbp.shape[1] - 1):
                neighbors = [
                    lbp[i-1, j-1], lbp[i-1, j], lbp[i-1, j+1],
                    lbp[i, j-1], lbp[i, j+1],
                    lbp[i+1, j-1], lbp[i+1, j], lbp[i+1, j+1]
                ]
                contrast[i, j] = np.std(neighbors)
        
        return np.mean(contrast)
    
    def _extract_hog_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract Histogram of Oriented Gradients features.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Calculate gradients
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Gradient magnitude and direction
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        direction = np.arctan2(grad_y, grad_x)
        
        # Convert direction to degrees
        direction = np.degrees(direction) % 180
        
        # Calculate HOG
        hog_features = self._calculate_hog(magnitude, direction)
        
        # Statistical features
        features = {
            'hog_mean': np.mean(hog_features),
            'hog_std': np.std(hog_features),
            'hog_entropy': self._calculate_entropy(hog_features),
            'hog_energy': np.sum(hog_features**2),
        }
        
        # Orientation statistics
        features.update({
            'grad_magnitude_mean': np.mean(magnitude),
            'grad_magnitude_std': np.std(magnitude),
            'grad_direction_mean': np.mean(direction),
            'grad_direction_std': np.std(direction),
        })
        
        return features
    
    def _calculate_hog(self, magnitude: np.ndarray, direction: np.ndarray, 
                      cell_size: int = 8, n_bins: int = 9) -> np.ndarray:
        """Calculate HOG descriptor."""
        h, w = magnitude.shape
        
        # Calculate number of cells
        n_cells_y = h // cell_size
        n_cells_x = w // cell_size
        
        # Initialize HOG
        hog = np.zeros((n_cells_y, n_cells_x, n_bins))
        
        # Calculate HOG for each cell
        for i in range(n_cells_y):
            for j in range(n_cells_x):
                # Extract cell
                y_start = i * cell_size
                y_end = y_start + cell_size
                x_start = j * cell_size
                x_end = x_start + cell_size
                
                cell_magnitude = magnitude[y_start:y_end, x_start:x_end]
                cell_direction = direction[y_start:y_end, x_start:x_end]
                
                # Calculate histogram
                hist = np.zeros(n_bins)
                for y in range(cell_size):
                    for x in range(cell_size):
                        mag = cell_magnitude[y, x]
                        angle = cell_direction[y, x]
                        
                        # Find bin
                        bin_idx = int(angle / (180 / n_bins)) % n_bins
                        hist[bin_idx] += mag
                
                hog[i, j] = hist
        
        return hog.flatten()
    
    def _extract_dct_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract Discrete Cosine Transform features.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Convert to float
        gray = gray.astype(np.float32) / 255.0
        
        # Calculate DCT
        dct = cv2.dct(gray)
        
        # Extract DCT features
        features = {
            'dct_mean': np.mean(dct),
            'dct_std': np.std(dct),
            'dct_energy': np.sum(dct**2),
            'dct_entropy': self._calculate_entropy(np.abs(dct).flatten()),
        }
        
        # Low and high frequency components
        h, w = dct.shape
        center_h, center_w = h // 2, w // 2
        
        # Low frequency (top-left quadrant)
        low_freq = dct[:center_h, :center_w]
        features['dct_low_freq_energy'] = np.sum(low_freq**2)
        
        # High frequency (bottom-right quadrant)
        high_freq = dct[center_h:, center_w:]
        features['dct_high_freq_energy'] = np.sum(high_freq**2)
        
        # Frequency ratio
        features['dct_freq_ratio'] = features['dct_high_freq_energy'] / (features['dct_low_freq_energy'] + 1e-10)
        
        # DCT coefficient statistics
        features.update(self._extract_dct_coefficient_stats(dct))
        
        return features
    
    def _extract_dct_coefficient_stats(self, dct: np.ndarray) -> Dict[str, float]:
        """Extract DCT coefficient statistics."""
        # Extract coefficients in zigzag order
        zigzag_coeffs = self._zigzag_scan(dct)
        
        features = {
            'dct_coeff_mean': np.mean(zigzag_coeffs),
            'dct_coeff_std': np.std(zigzag_coeffs),
            'dct_coeff_skewness': self._calculate_skewness(zigzag_coeffs),
            'dct_coeff_kurtosis': self._calculate_kurtosis(zigzag_coeffs),
        }
        
        # Energy distribution
        energy_cumsum = np.cumsum(zigzag_coeffs**2)
        total_energy = energy_cumsum[-1]
        
        # Find 90% energy point
        energy_90_idx = np.where(energy_cumsum >= 0.9 * total_energy)[0]
        if len(energy_90_idx) > 0:
            features['dct_energy_90_percent'] = energy_90_idx[0] / len(zigzag_coeffs)
        else:
            features['dct_energy_90_percent'] = 1.0
        
        return features
    
    def _zigzag_scan(self, matrix: np.ndarray) -> np.ndarray:
        """Zigzag scan of 2D matrix."""
        h, w = matrix.shape
        result = []
        
        for i in range(h + w - 1):
            if i % 2 == 0:  # Even diagonal
                for j in range(min(i, h - 1), max(0, i - w + 1) - 1, -1):
                    result.append(matrix[j, i - j])
            else:  # Odd diagonal
                for j in range(max(0, i - w + 1), min(i, h - 1) + 1):
                    result.append(matrix[j, i - j])
        
        return np.array(result)
    
    def _extract_color_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract color space analysis features.
        """
        if len(image.shape) != 3:
            return {}
        
        features = {}
        
        # RGB features
        features.update(self._extract_rgb_features(image))
        
        # HSV features
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        features.update(self._extract_hsv_features(hsv))
        
        # YCbCr features
        ycbcr = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
        features.update(self._extract_ycbcr_features(ycbcr))
        
        # Lab features
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        features.update(self._extract_lab_features(lab))
        
        return features
    
    def _extract_rgb_features(self, image: np.ndarray) -> Dict[str, float]:
        """Extract RGB color features."""
        features = {}
        
        for i, channel in enumerate(['r', 'g', 'b']):
            channel_data = image[:, :, i].flatten()
            features.update({
                f'rgb_{channel}_mean': np.mean(channel_data),
                f'rgb_{channel}_std': np.std(channel_data),
                f'rgb_{channel}_skewness': self._calculate_skewness(channel_data),
                f'rgb_{channel}_kurtosis': self._calculate_kurtosis(channel_data),
            })
        
        # Color correlations
        r, g, b = image[:, :, 0].flatten(), image[:, :, 1].flatten(), image[:, :, 2].flatten()
        features['rgb_rg_correlation'] = np.corrcoef(r, g)[0, 1] if not np.isnan(np.corrcoef(r, g)[0, 1]) else 0
        features['rgb_rb_correlation'] = np.corrcoef(r, b)[0, 1] if not np.isnan(np.corrcoef(r, b)[0, 1]) else 0
        features['rgb_gb_correlation'] = np.corrcoef(g, b)[0, 1] if not np.isnan(np.corrcoef(g, b)[0, 1]) else 0
        
        return features
    
    def _extract_hsv_features(self, hsv: np.ndarray) -> Dict[str, float]:
        """Extract HSV color features."""
        features = {}
        
        for i, channel in enumerate(['h', 's', 'v']):
            channel_data = hsv[:, :, i].flatten()
            features.update({
                f'hsv_{channel}_mean': np.mean(channel_data),
                f'hsv_{channel}_std': np.std(channel_data),
                f'hsv_{channel}_entropy': self._calculate_entropy(channel_data),
            })
        
        return features
    
    def _extract_ycbcr_features(self, ycbcr: np.ndarray) -> Dict[str, float]:
        """Extract YCbCr color features."""
        features = {}
        
        for i, channel in enumerate(['y', 'cb', 'cr']):
            channel_data = ycbcr[:, :, i].flatten()
            features.update({
                f'ycbcr_{channel}_mean': np.mean(channel_data),
                f'ycbcr_{channel}_std': np.std(channel_data),
            })
        
        return features
    
    def _extract_lab_features(self, lab: np.ndarray) -> Dict[str, float]:
        """Extract Lab color features."""
        features = {}
        
        for i, channel in enumerate(['l', 'a', 'b']):
            channel_data = lab[:, :, i].flatten()
            features.update({
                f'lab_{channel}_mean': np.mean(channel_data),
                f'lab_{channel}_std': np.std(channel_data),
            })
        
        return features
    
    def _extract_noise_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        Extract noise residual features.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Convert to float
        gray = gray.astype(np.float32) / 255.0
        
        # Denoise using bilateral filter
        denoised = cv2.bilateralFilter((gray * 255).astype(np.uint8), 9, 75, 75).astype(np.float32) / 255.0
        
        # Extract noise residual
        noise = gray - denoised
        
        # Noise features
        features = {
            'noise_mean': np.mean(noise),
            'noise_std': np.std(noise),
            'noise_var': np.var(noise),
            'noise_energy': np.sum(noise**2),
            'noise_entropy': self._calculate_entropy(np.abs(noise).flatten()),
        }
        
        # Noise frequency analysis
        noise_fft = np.fft.fft2(noise)
        noise_spectrum = np.abs(np.fft.fftshift(noise_fft))
        
        features.update({
            'noise_spectrum_mean': np.mean(noise_spectrum),
            'noise_spectrum_std': np.std(noise_spectrum),
            'noise_spectrum_energy': np.sum(noise_spectrum**2),
        })
        
        return features
    
    def _calculate_entropy(self, data: np.ndarray) -> float:
        """Calculate entropy of data."""
        # Create histogram
        hist, _ = np.histogram(data, bins=256, range=(np.min(data), np.max(data)))
        hist = hist.astype(np.float32) / np.sum(hist)
        
        # Calculate entropy
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        
        return entropy
    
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
    
    def extract_features_batch(self, images: List[np.ndarray]) -> List[Dict[str, float]]:
        """
        Extract features from a batch of images.
        
        Args:
            images: List of images
            
        Returns:
            List of feature dictionaries
        """
        features_list = []
        for img in images:
            features = self.extract_all_features(img)
            features_list.append(features)
        
        return features_list
    
    def get_feature_names(self) -> List[str]:
        """
        Get list of all feature names.
        
        Returns:
            List of feature names
        """
        # Create a dummy image to get feature names
        dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        features = self.extract_all_features(dummy_image)
        return list(features.keys())


def extract_comprehensive_features(
    image: np.ndarray,
    extractor: Optional[ComprehensiveFeatureExtractor] = None
) -> Dict[str, float]:
    """
    Extract comprehensive features from an image.
    
    Args:
        image: Input image
        extractor: Feature extractor instance
        
    Returns:
        Dictionary of extracted features
    """
    if extractor is None:
        extractor = ComprehensiveFeatureExtractor()
    
    return extractor.extract_all_features(image)


if __name__ == "__main__":
    # Example usage
    import matplotlib.pyplot as plt
    
    # Create sample image
    sample_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Extract comprehensive features
    extractor = ComprehensiveFeatureExtractor()
    features = extractor.extract_all_features(sample_image)
    
    print(f"Extracted {len(features)} features:")
    for key, value in features.items():
        print(f"  {key}: {value:.4f}")
    
    # Get feature names
    feature_names = extractor.get_feature_names()
    print(f"\nTotal feature count: {len(feature_names)}")
