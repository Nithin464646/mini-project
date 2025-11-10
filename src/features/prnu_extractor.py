"""
Photo Response Non-Uniformity (PRNU) feature extraction for detecting camera sensor noise.
"""

import numpy as np
import cv2
from scipy import ndimage
from scipy.fft import fft2, ifft2, fftshift
from typing import Tuple, Optional, Union
import torch


class PRNUExtractor:
    """
    Extract Photo Response Non-Uniformity (PRNU) features from images.
    PRNU is a unique fingerprint of camera sensors that can help distinguish
    real camera images from AI-generated ones.
    """
    
    def __init__(self, denoising_filter: str = 'bm3d'):
        """
        Initialize PRNU extractor.
        
        Args:
            denoising_filter: Denoising method ('bm3d', 'wiener', 'gaussian')
        """
        self.denoising_filter = denoising_filter
        
    def extract_prnu_noise(self, image: np.ndarray) -> np.ndarray:
        """
        Extract PRNU noise from an image.
        
        Args:
            image: Input image (H, W, C) or (H, W)
            
        Returns:
            PRNU noise pattern
        """
        if len(image.shape) == 3:
            # Convert to grayscale for PRNU extraction
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Convert to float
        gray = gray.astype(np.float64) / 255.0
        
        # Denoise the image
        denoised = self._denoise_image(gray)
        
        # Extract noise residual
        noise = gray - denoised
        
        # Apply Wiener filter to enhance PRNU pattern
        prnu = self._wiener_filter(noise)
        
        return prnu
    
    def _denoise_image(self, image: np.ndarray) -> np.ndarray:
        """
        Denoise image using specified method.
        
        Args:
            image: Input grayscale image
            
        Returns:
            Denoised image
        """
        if self.denoising_filter == 'bm3d':
            return self._bm3d_denoise(image)
        elif self.denoising_filter == 'wiener':
            return self._wiener_denoise(image)
        elif self.denoising_filter == 'gaussian':
            return self._gaussian_denoise(image)
        else:
            raise ValueError(f"Unknown denoising filter: {self.denoising_filter}")
    
    def _bm3d_denoise(self, image: np.ndarray) -> np.ndarray:
        """
        BM3D denoising (simplified version).
        """
        # For simplicity, using bilateral filter as BM3D approximation
        denoised = cv2.bilateralFilter(
            (image * 255).astype(np.uint8), 
            d=9, 
            sigmaColor=75, 
            sigmaSpace=75
        ).astype(np.float64) / 255.0
        
        return denoised
    
    def _wiener_denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Wiener filter denoising.
        """
        # Estimate noise variance
        noise_var = np.var(image - cv2.GaussianBlur(image, (5, 5), 0))
        
        # Wiener filter
        kernel = np.ones((3, 3), np.float32) / 9
        local_mean = cv2.filter2D(image, -1, kernel)
        local_var = cv2.filter2D(image**2, -1, kernel) - local_mean**2
        
        # Avoid division by zero
        local_var = np.maximum(local_var, noise_var)
        
        denoised = local_mean + (local_var - noise_var) / local_var * (image - local_mean)
        
        return np.clip(denoised, 0, 1)
    
    def _gaussian_denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Gaussian filter denoising.
        """
        return cv2.GaussianBlur(image, (5, 5), 1.0)
    
    def _wiener_filter(self, noise: np.ndarray) -> np.ndarray:
        """
        Apply Wiener filter to enhance PRNU pattern.
        """
        # Estimate noise power spectrum
        noise_fft = fft2(noise)
        noise_power = np.abs(noise_fft)**2
        
        # Smooth the power spectrum
        noise_power_smooth = ndimage.gaussian_filter(noise_power, sigma=1.0)
        
        # Wiener filter
        wiener_filter = noise_power_smooth / (noise_power_smooth + 1e-6)
        
        # Apply filter
        filtered_fft = noise_fft * wiener_filter
        filtered_noise = np.real(ifft2(filtered_fft))
        
        return filtered_noise
    
    def extract_prnu_features(self, image: np.ndarray) -> dict:
        """
        Extract comprehensive PRNU features from an image.
        
        Args:
            image: Input image (H, W, C) or (H, W)
            
        Returns:
            Dictionary containing PRNU features
        """
        # Extract PRNU noise
        prnu_noise = self.extract_prnu_noise(image)
        
        # Statistical features
        features = {
            'prnu_mean': np.mean(prnu_noise),
            'prnu_std': np.std(prnu_noise),
            'prnu_var': np.var(prnu_noise),
            'prnu_skewness': self._calculate_skewness(prnu_noise),
            'prnu_kurtosis': self._calculate_kurtosis(prnu_noise),
        }
        
        # Frequency domain features
        prnu_fft = fft2(prnu_noise)
        prnu_spectrum = np.abs(fftshift(prnu_fft))
        
        features.update({
            'prnu_spectrum_mean': np.mean(prnu_spectrum),
            'prnu_spectrum_std': np.std(prnu_spectrum),
            'prnu_spectrum_energy': np.sum(prnu_spectrum**2),
        })
        
        # Spatial correlation features
        features.update(self._extract_spatial_features(prnu_noise))
        
        return features
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness of data."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 3)
    
    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis of data."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 4) - 3
    
    def _extract_spatial_features(self, prnu_noise: np.ndarray) -> dict:
        """
        Extract spatial correlation features from PRNU noise.
        """
        features = {}
        
        # Horizontal correlation
        h_corr = np.corrcoef(prnu_noise[:-1, :].flatten(), prnu_noise[1:, :].flatten())[0, 1]
        features['prnu_h_correlation'] = h_corr if not np.isnan(h_corr) else 0
        
        # Vertical correlation
        v_corr = np.corrcoef(prnu_noise[:, :-1].flatten(), prnu_noise[:, 1:].flatten())[0, 1]
        features['prnu_v_correlation'] = v_corr if not np.isnan(v_corr) else 0
        
        # Diagonal correlation
        d_corr = np.corrcoef(prnu_noise[:-1, :-1].flatten(), prnu_noise[1:, 1:].flatten())[0, 1]
        features['prnu_d_correlation'] = d_corr if not np.isnan(d_corr) else 0
        
        return features
    
    def extract_prnu_fingerprint(self, images: list) -> np.ndarray:
        """
        Extract camera fingerprint from multiple images of the same camera.
        
        Args:
            images: List of images from the same camera
            
        Returns:
            Camera fingerprint (PRNU pattern)
        """
        if not images:
            raise ValueError("No images provided")
        
        # Extract PRNU noise from each image
        prnu_noises = []
        for img in images:
            prnu_noise = self.extract_prnu_noise(img)
            prnu_noises.append(prnu_noise)
        
        # Average the PRNU patterns to get camera fingerprint
        fingerprint = np.mean(prnu_noises, axis=0)
        
        return fingerprint
    
    def detect_camera_match(self, image: np.ndarray, fingerprint: np.ndarray) -> dict:
        """
        Detect if an image matches a camera fingerprint.
        
        Args:
            image: Input image
            fingerprint: Camera fingerprint
            
        Returns:
            Dictionary with match statistics
        """
        # Extract PRNU noise from image
        prnu_noise = self.extract_prnu_noise(image)
        
        # Normalize both patterns
        prnu_norm = (prnu_noise - np.mean(prnu_noise)) / np.std(prnu_noise)
        fingerprint_norm = (fingerprint - np.mean(fingerprint)) / np.std(fingerprint)
        
        # Calculate correlation
        correlation = np.corrcoef(prnu_norm.flatten(), fingerprint_norm.flatten())[0, 1]
        
        # Calculate PCE (Peak-to-Correlation Energy)
        pce = self._calculate_pce(prnu_norm, fingerprint_norm)
        
        return {
            'correlation': correlation if not np.isnan(correlation) else 0,
            'pce': pce,
            'match_probability': self._calculate_match_probability(correlation, pce)
        }
    
    def _calculate_pce(self, pattern1: np.ndarray, pattern2: np.ndarray) -> float:
        """
        Calculate Peak-to-Correlation Energy ratio.
        """
        # Cross-correlation
        correlation = cv2.matchTemplate(pattern1, pattern2, cv2.TM_CCOEFF_NORMED)
        
        # Find peak
        peak_value = np.max(correlation)
        
        # Calculate energy
        energy = np.sum(correlation**2)
        
        # PCE
        pce = peak_value**2 / (energy + 1e-10)
        
        return pce
    
    def _calculate_match_probability(self, correlation: float, pce: float) -> float:
        """
        Calculate probability of camera match based on correlation and PCE.
        """
        # Simple heuristic - in practice, this would be based on training data
        prob = 0.5 * (1 + np.tanh(10 * (correlation - 0.1))) * (1 + np.tanh(5 * (pce - 0.5)))
        return np.clip(prob, 0, 1)


def extract_prnu_features_batch(images: list, extractor: Optional[PRNUExtractor] = None) -> list:
    """
    Extract PRNU features from a batch of images.
    
    Args:
        images: List of images
        extractor: PRNU extractor instance
        
    Returns:
        List of feature dictionaries
    """
    if extractor is None:
        extractor = PRNUExtractor()
    
    features_list = []
    for img in images:
        features = extractor.extract_prnu_features(img)
        features_list.append(features)
    
    return features_list


if __name__ == "__main__":
    # Example usage
    import matplotlib.pyplot as plt
    
    # Create sample image
    sample_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Extract PRNU features
    extractor = PRNUExtractor()
    features = extractor.extract_prnu_features(sample_image)
    
    print("PRNU Features:")
    for key, value in features.items():
        print(f"  {key}: {value:.4f}")
    
    # Extract PRNU noise pattern
    prnu_noise = extractor.extract_prnu_noise(sample_image)
    
    print(f"\nPRNU noise shape: {prnu_noise.shape}")
    print(f"PRNU noise range: [{np.min(prnu_noise):.4f}, {np.max(prnu_noise):.4f}]")
