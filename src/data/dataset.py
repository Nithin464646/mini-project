"""
Dataset management and data loading utilities for AI-generated image detection.
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Tuple, List, Optional, Dict, Any
import json
from pathlib import Path


class AIImageDataset(Dataset):
    """
    Custom dataset class for AI-generated image detection.
    
    Args:
        data_dir: Directory containing the dataset
        split: Dataset split ('train', 'val', 'test')
        transform: Albumentations transform pipeline
        balance_classes: Whether to balance real vs AI-generated samples
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        transform: Optional[A.Compose] = None,
        balance_classes: bool = True
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.balance_classes = balance_classes
        
        # Load dataset metadata
        self.metadata = self._load_metadata()
        self.samples = self._prepare_samples()
        
    def _load_metadata(self) -> Dict[str, Any]:
        """Load dataset metadata from JSON file."""
        split_dir = self.data_dir / self.split
        split_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = split_dir / f"{self.split}_metadata.json"
        
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                return json.load(f)
        else:
            # Create metadata if it doesn't exist
            return self._create_metadata()
    
    def _create_metadata(self) -> Dict[str, Any]:
        """Create metadata by scanning the dataset directory."""
        metadata = {
            'real_images': [],
            'ai_images': [],
            'total_samples': 0,
            'class_distribution': {'real': 0, 'ai': 0}
        }
        
        # Scan for real images
        split_dir = self.data_dir / self.split
        real_dir = split_dir / 'real'
        if real_dir.exists():
            for img_path in real_dir.glob('**/*.jpg'):
                metadata['real_images'].append(str(img_path))
                metadata['class_distribution']['real'] += 1
        
        # Scan for AI-generated images
        ai_dir = split_dir / 'ai'
        if ai_dir.exists():
            for img_path in ai_dir.glob('**/*.jpg'):
                metadata['ai_images'].append(str(img_path))
                metadata['class_distribution']['ai'] += 1
        
        metadata['total_samples'] = sum(metadata['class_distribution'].values())
        
        # Save metadata
        metadata_path = split_dir / f"{self.split}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return metadata
    
    def _prepare_samples(self) -> List[Tuple[str, int]]:
        """Prepare list of (image_path, label) tuples."""
        samples = []
        
        # Add real images (label = 0)
        for img_path in self.metadata['real_images']:
            samples.append((img_path, 0))
        
        # Add AI images (label = 1)
        for img_path in self.metadata['ai_images']:
            samples.append((img_path, 1))
        
        # Balance classes if requested
        if self.balance_classes:
            samples = self._balance_classes(samples)
        
        return samples
    
    def _balance_classes(self, samples: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
        """Balance the number of samples from each class."""
        import random
        real_samples = [s for s in samples if s[1] == 0]
        ai_samples = [s for s in samples if s[1] == 1]
        
        min_samples = min(len(real_samples), len(ai_samples))
        if min_samples == 0:
            return samples
        
        # Randomly sample to balance using Python's random.sample (handles list of tuples)
        random.seed(42)
        real_balanced = random.sample(real_samples, min_samples)
        ai_balanced = random.sample(ai_samples, min_samples)
        
        balanced = real_balanced + ai_balanced
        random.shuffle(balanced)
        return balanced
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get a sample from the dataset."""
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        else:
            # Default transform
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        return image, label


def get_default_transforms(image_size: int = 224) -> Dict[str, A.Compose]:
    """
    Get default transform pipelines for training and validation.
    
    Args:
        image_size: Target image size for resizing
        
    Returns:
        Dictionary containing train and val transforms
    """
    
    train_transform = A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.RandomGamma(p=0.3),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.Blur(blur_limit=3, p=0.1),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    val_transform = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    return {
        'train': train_transform,
        'val': val_transform,
        'test': val_transform
    }


def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    train_split: float = 0.7,
    val_split: float = 0.15
) -> Dict[str, DataLoader]:
    """
    Create data loaders for training, validation, and testing.
    
    Args:
        data_dir: Directory containing the dataset
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes
        image_size: Target image size
        train_split: Fraction of data for training
        val_split: Fraction of data for validation
        
    Returns:
        Dictionary containing train, val, and test data loaders
    """
    
    transforms = get_default_transforms(image_size)
    
    # Create datasets
    train_dataset = AIImageDataset(
        data_dir=data_dir,
        split='train',
        transform=transforms['train']
    )
    
    val_dataset = AIImageDataset(
        data_dir=data_dir,
        split='val',
        transform=transforms['val']
    )
    
    test_dataset = AIImageDataset(
        data_dir=data_dir,
        split='test',
        transform=transforms['test']
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }


class DatasetSplitter:
    """
    Utility class for splitting datasets into train/val/test splits.
    """
    
    @staticmethod
    def split_dataset(
        data_dir: str,
        train_split: float = 0.7,
        val_split: float = 0.15,
        test_split: float = 0.15,
        random_seed: int = 42
    ) -> None:
        """
        Split dataset into train/val/test directories.
        
        Args:
            data_dir: Root directory containing 'real' and 'ai' subdirectories
            train_split: Fraction for training set
            val_split: Fraction for validation set
            test_split: Fraction for test set
            random_seed: Random seed for reproducibility
        """
        
        np.random.seed(random_seed)
        data_path = Path(data_dir)
        
        for class_name in ['real', 'ai']:
            class_dir = data_path / class_name
            if not class_dir.exists():
                continue
            
            # Get all images
            images = list(class_dir.glob('**/*.jpg'))
            np.random.shuffle(images)
            
            # Calculate split indices
            n_total = len(images)
            n_train = int(n_total * train_split)
            n_val = int(n_total * val_split)
            
            # Split images
            train_images = images[:n_train]
            val_images = images[n_train:n_train + n_val]
            test_images = images[n_train + n_val:]
            
            # Create split directories
            for split_name, split_images in [
                ('train', train_images),
                ('val', val_images),
                ('test', test_images)
            ]:
                split_dir = data_path / split_name / class_name
                split_dir.mkdir(parents=True, exist_ok=True)
                
                # Copy images to split directories
                for img_path in split_images:
                    import shutil
                    shutil.copy2(img_path, split_dir / img_path.name)
        
        print(f"Dataset split completed:")
        print(f"  Train: {train_split:.1%}")
        print(f"  Validation: {val_split:.1%}")
        print(f"  Test: {test_split:.1%}")


if __name__ == "__main__":
    # Example usage
    data_dir = "data/processed"
    
    # Split dataset if needed
    # DatasetSplitter.split_dataset("data/raw")
    
    # Create data loaders
    loaders = create_data_loaders(data_dir, batch_size=16)
    
    # Test data loading
    for batch_idx, (images, labels) in enumerate(loaders['train']):
        print(f"Batch {batch_idx}: Images shape: {images.shape}, Labels: {labels}")
        if batch_idx >= 2:  # Test only first few batches
            break
