"""
Image preprocessing utilities.
"""

import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Union, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2


def preprocess_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    normalize: bool = True,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> np.ndarray:
    """
    Preprocess image for model input.
    
    Args:
        image: Input image as numpy array
        target_size: Target size (height, width)
        normalize: Whether to normalize
        mean: Normalization mean values
        std: Normalization std values
        
    Returns:
        Preprocessed image
    """
    # Resize image
    resized = cv2.resize(image, (target_size[1], target_size[0]))
    if resized is None:
        raise ValueError("Failed to resize image")
    
    # Convert to float and normalize
    if normalize:
        resized = resized.astype(np.float32) / 255.0
        
        # Normalize with ImageNet statistics
        for i in range(3):
            resized[:, :, i] = (resized[:, :, i] - mean[i]) / std[i]
    
    return resized


def augment_image(
    image: np.ndarray,
    augment_type: str = 'train',
    target_size: Tuple[int, int] = (224, 224)
) -> np.ndarray:
    """
    Apply data augmentation to image.
    
    Args:
        image: Input image
        augment_type: Type of augmentation ('train', 'val', 'test')
        target_size: Target size
        
    Returns:
        Augmented image
    """
    if augment_type == 'train':
        transform = A.Compose([
            A.Resize(target_size[0], target_size[1]),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.RandomGamma(p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
            A.Blur(blur_limit=3, p=0.1),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        transform = A.Compose([
            A.Resize(target_size[0], target_size[1]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    transformed = transform(image=image)
    return transformed['image']


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int],
    keep_aspect_ratio: bool = True,
    padding_color: Tuple[int, int, int] = (0, 0, 0)
) -> np.ndarray:
    """
    Resize image with optional aspect ratio preservation.
    
    Args:
        image: Input image
        target_size: Target size (height, width)
        keep_aspect_ratio: Whether to keep aspect ratio
        padding_color: Color for padding
        
    Returns:
        Resized image
    """
    if not keep_aspect_ratio:
        resized = cv2.resize(image, (target_size[1], target_size[0]))
        if resized is None:
            raise ValueError("Failed to resize image")
        return resized
    
    h, w = image.shape[:2]
    target_h, target_w = target_size
    
    # Calculate scaling factor
    scale = min(target_h / h, target_w / w)
    
    # Calculate new size
    new_h = int(h * scale)
    new_w = int(w * scale)
    
    # Resize image
    resized = cv2.resize(image, (new_w, new_h))
    if resized is None:
        raise ValueError("Failed to resize image")
    
    # Create padded image
    padded = np.full((target_h, target_w, 3), padding_color, dtype=np.uint8)
    
    # Calculate padding
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    
    # Place resized image in center
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return padded


def normalize_image(
    image: np.ndarray,
    method: str = 'imagenet',
    mean: Optional[Tuple[float, float, float]] = None,
    std: Optional[Tuple[float, float, float]] = None
) -> np.ndarray:
    """
    Normalize image.
    
    Args:
        image: Input image
        method: Normalization method ('imagenet', 'custom', 'minmax')
        mean: Custom mean values
        std: Custom std values
        
    Returns:
        Normalized image
    """
    if method == 'imagenet':
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
    elif method == 'minmax':
        return (image - image.min()) / (image.max() - image.min() + 1e-8)
    elif method == 'custom':
        if mean is None or std is None:
            raise ValueError("Mean and std must be provided for custom normalization")
    
    if mean and std:
        normalized = image.copy().astype(np.float32)
        for i in range(3):
            normalized[:, :, i] = (normalized[:, :, i] - mean[i]) / std[i]
        return normalized
    
    return image


def convert_color_space(
    image: np.ndarray,
    from_space: str = 'rgb',
    to_space: str = 'hsv'
) -> np.ndarray:
    """
    Convert image between color spaces.
    
    Args:
        image: Input image
        from_space: Source color space
        to_space: Target color space
        
    Returns:
        Converted image
    """
    if from_space == 'rgb' and to_space == 'hsv':
        converted = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        if converted is None:
            raise ValueError("Failed to convert color space")
        return converted
    elif from_space == 'rgb' and to_space == 'lab':
        converted = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        if converted is None:
            raise ValueError("Failed to convert color space")
        return converted
    elif from_space == 'rgb' and to_space == 'ycbcr':
        converted = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
        if converted is None:
            raise ValueError("Failed to convert color space")
        return converted
    elif from_space == 'bgr' and to_space == 'rgb':
        converted = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if converted is None:
            raise ValueError("Failed to convert color space")
        return converted
    elif from_space == 'bgr' and to_space == 'hsv':
        converted = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        if converted is None:
            raise ValueError("Failed to convert color space")
        return converted
    else:
        raise ValueError(f"Unsupported color space conversion: {from_space} -> {to_space}")


def apply_noise(
    image: np.ndarray,
    noise_type: str = 'gaussian',
    intensity: float = 0.1,
    **kwargs
) -> np.ndarray:
    """
    Apply noise to image.
    
    Args:
        image: Input image
        noise_type: Type of noise ('gaussian', 'salt_pepper', 'poisson')
        intensity: Noise intensity
        **kwargs: Additional noise parameters
        
    Returns:
        Noisy image
    """
    noisy = image.copy().astype(np.float32)
    
    if noise_type == 'gaussian':
        noise = np.random.normal(0, intensity * 255, image.shape)
        noisy = noisy + noise
    elif noise_type == 'salt_pepper':
        salt_pepper_ratio = kwargs.get('salt_pepper_ratio', 0.5)
        noise = np.random.random(image.shape[:2])
        noisy[noise < intensity * salt_pepper_ratio] = 0
        noisy[noise > 1 - intensity * (1 - salt_pepper_ratio)] = 255
    elif noise_type == 'poisson':
        noisy = np.random.poisson(noisy)
    
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_blur(
    image: np.ndarray,
    blur_type: str = 'gaussian',
    kernel_size: int = 5,
    **kwargs
) -> np.ndarray:
    """
    Apply blur to image.
    
    Args:
        image: Input image
        blur_type: Type of blur ('gaussian', 'motion', 'box')
        kernel_size: Kernel size
        **kwargs: Additional blur parameters
        
    Returns:
        Blurred image
    """
    if blur_type == 'gaussian':
        sigma = kwargs.get('sigma', 1.0)
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
        if blurred is None:
            raise ValueError("Failed to apply Gaussian blur")
        return blurred
    elif blur_type == 'motion':
        angle = kwargs.get('angle', 0)
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        if blurred is None:
            raise ValueError("Failed to apply motion blur")
        return blurred
    elif blur_type == 'box':
        blurred = cv2.boxFilter(image, -1, (kernel_size, kernel_size))
        if blurred is None:
            raise ValueError("Failed to apply box blur")
        return blurred
    else:
        raise ValueError(f"Unsupported blur type: {blur_type}")


def apply_compression(
    image: np.ndarray,
    quality: int = 95,
    format: str = 'JPEG'
) -> np.ndarray:
    """
    Apply compression to image.
    
    Args:
        image: Input image
        quality: Compression quality (1-100)
        format: Compression format
        
    Returns:
        Compressed image
    """
    # Convert to PIL Image
    pil_image = Image.fromarray(image)
    
    # Save to memory with compression
    import io
    buffer = io.BytesIO()
    pil_image.save(buffer, format=format, quality=quality)
    buffer.seek(0)
    
    # Load compressed image
    compressed = Image.open(buffer)
    return np.array(compressed)


def create_image_pyramid(
    image: np.ndarray,
    scales: list = [0.5, 0.75, 1.0, 1.25, 1.5]
) -> list:
    """
    Create image pyramid at different scales.
    
    Args:
        image: Input image
        scales: List of scale factors
        
    Returns:
        List of scaled images
    """
    pyramid = []
    
    for scale in scales:
        h, w = image.shape[:2]
        new_h = int(h * scale)
        new_w = int(w * scale)
        
        scaled = cv2.resize(image, (new_w, new_h))
        if scaled is None:
            raise ValueError("Failed to resize image in pyramid")
        pyramid.append(scaled)
    
    return pyramid


def extract_patches(
    image: np.ndarray,
    patch_size: Tuple[int, int] = (64, 64),
    stride: Tuple[int, int] = (32, 32),
    padding: bool = True
) -> list:
    """
    Extract patches from image.
    
    Args:
        image: Input image
        patch_size: Size of patches (height, width)
        stride: Stride for patch extraction
        padding: Whether to pad image
        
    Returns:
        List of patches
    """
    h, w = image.shape[:2]
    patch_h, patch_w = patch_size
    stride_h, stride_w = stride
    
    if padding:
        # Calculate padding needed
        pad_h = (patch_h - h % stride_h) % stride_h
        pad_w = (patch_w - w % stride_w) % stride_w
        
        # Pad image
        padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
    else:
        padded = image
    
    patches = []
    
    for y in range(0, padded.shape[0] - patch_h + 1, stride_h):
        for x in range(0, padded.shape[1] - patch_w + 1, stride_w):
            patch = padded[y:y+patch_h, x:x+patch_w]
            patches.append(patch)
    
    return patches


def reconstruct_from_patches(
    patches: list,
    original_size: Tuple[int, int],
    patch_size: Tuple[int, int] = (64, 64),
    stride: Tuple[int, int] = (32, 32)
) -> np.ndarray:
    """
    Reconstruct image from patches.
    
    Args:
        patches: List of patches
        original_size: Original image size (height, width)
        patch_size: Size of patches
        stride: Stride used for extraction
        
    Returns:
        Reconstructed image
    """
    h, w = original_size
    patch_h, patch_w = patch_size
    stride_h, stride_w = stride
    
    # Initialize reconstructed image
    reconstructed = np.zeros((h, w, 3), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    
    patch_idx = 0
    
    for y in range(0, h - patch_h + 1, stride_h):
        for x in range(0, w - patch_w + 1, stride_w):
            if patch_idx < len(patches):
                patch = patches[patch_idx].astype(np.float32)
                
                # Add patch to reconstructed image
                reconstructed[y:y+patch_h, x:x+patch_w] += patch
                count[y:y+patch_h, x:x+patch_w] += 1
                
                patch_idx += 1
    
    # Normalize by count
    count = np.maximum(count, 1)
    for c in range(3):
        reconstructed[:, :, c] /= count
    
    return reconstructed.astype(np.uint8)


if __name__ == "__main__":
    # Example usage
    import matplotlib.pyplot as plt
    
    # Create sample image
    sample_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Test preprocessing
    preprocessed = preprocess_image(sample_image)
    print(f"Preprocessed image shape: {preprocessed.shape}")
    print(f"Preprocessed image range: [{preprocessed.min():.3f}, {preprocessed.max():.3f}]")
    
    # Test resizing with aspect ratio
    resized = resize_image(sample_image, (300, 200), keep_aspect_ratio=True)
    print(f"Resized image shape: {resized.shape}")
    
    # Test color space conversion
    hsv_image = convert_color_space(sample_image, 'rgb', 'hsv')
    print(f"HSV image shape: {hsv_image.shape}")
    
    # Test noise application
    noisy_image = apply_noise(sample_image, 'gaussian', 0.1)
    print(f"Noisy image shape: {noisy_image.shape}")
    
    # Test patch extraction
    patches = extract_patches(sample_image, (64, 64), (32, 32))
    print(f"Extracted {len(patches)} patches")
    
    # Test image pyramid
    pyramid = create_image_pyramid(sample_image)
    print(f"Created pyramid with {len(pyramid)} levels")
