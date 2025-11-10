"""
Data acquisition utilities for downloading and organizing datasets.
"""

import os
import requests
import zipfile
import tarfile
from pathlib import Path
from typing import List, Optional, Dict, Any
import json
from tqdm import tqdm
import hashlib


class DatasetDownloader:
    """
    Utility class for downloading and organizing image datasets.
    """
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def download_file(self, url: str, filename: str, expected_hash: Optional[str] = None) -> Path:
        """
        Download a file with progress bar and optional hash verification.
        
        Args:
            url: URL to download from
            filename: Local filename to save as
            expected_hash: Expected SHA256 hash for verification
            
        Returns:
            Path to downloaded file
        """
        filepath = self.data_dir / filename
        
        # Skip if file already exists and hash matches
        if filepath.exists() and expected_hash:
            if self._verify_hash(filepath, expected_hash):
                print(f"File {filename} already exists and hash matches. Skipping download.")
                return filepath
        
        print(f"Downloading {filename}...")
        
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filepath, 'wb') as f, tqdm(
            desc=filename,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        # Verify hash if provided
        if expected_hash and not self._verify_hash(filepath, expected_hash):
            filepath.unlink()
            raise ValueError(f"Hash verification failed for {filename}")
        
        print(f"Downloaded {filename} successfully.")
        return filepath
    
    def _verify_hash(self, filepath: Path, expected_hash: str) -> bool:
        """Verify SHA256 hash of a file."""
        sha256_hash = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest() == expected_hash
    
    def extract_archive(self, archive_path: Path, extract_to: Optional[Path] = None) -> Path:
        """
        Extract archive file (zip, tar, tar.gz).
        
        Args:
            archive_path: Path to archive file
            extract_to: Directory to extract to (default: same as archive)
            
        Returns:
            Path to extracted directory
        """
        if extract_to is None:
            extract_to = archive_path.parent / archive_path.stem
        
        extract_to.mkdir(parents=True, exist_ok=True)
        
        print(f"Extracting {archive_path.name}...")
        
        if archive_path.suffix == '.zip':
            with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
        elif archive_path.suffix in ['.tar', '.gz'] or archive_path.suffixes[-2:] == ['.tar', '.gz']:
            with tarfile.open(archive_path, 'r:*') as tar_ref:
                tar_ref.extractall(extract_to)
        else:
            raise ValueError(f"Unsupported archive format: {archive_path.suffix}")
        
        print(f"Extracted to {extract_to}")
        return extract_to


class RealImageDownloader(DatasetDownloader):
    """
    Downloader for real image datasets.
    """
    
    def download_sample_datasets(self) -> Dict[str, Path]:
        """
        Download sample real image datasets for testing.
        
        Returns:
            Dictionary mapping dataset names to their paths
        """
        datasets = {}
        
        # Sample dataset URLs (these would be replaced with actual dataset URLs)
        sample_datasets = {
            "coco_sample": {
                "url": "https://images.cocodataset.org/zips/val2017.zip",
                "filename": "coco_val2017.zip",
                "description": "COCO validation set sample"
            }
        }
        
        for name, info in sample_datasets.items():
            try:
                filepath = self.download_file(info["url"], info["filename"])
                extract_path = self.extract_archive(filepath)
                datasets[name] = extract_path
                print(f"Downloaded {info['description']}")
            except Exception as e:
                print(f"Failed to download {name}: {e}")
        
        return datasets


class AIImageDownloader(DatasetDownloader):
    """
    Downloader for AI-generated image datasets.
    """
    
    def create_sample_ai_dataset(self, num_samples: int = 1000) -> Path:
        """
        Create a sample AI-generated dataset using placeholder images.
        This is a placeholder function - in practice, you would download
        actual AI-generated images from various sources.
        
        Args:
            num_samples: Number of sample images to create
            
        Returns:
            Path to created dataset directory
        """
        ai_dir = self.data_dir / "ai_generated"
        ai_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Creating {num_samples} sample AI-generated images...")
        print("Note: This creates placeholder images. In practice, you would download")
        print("actual AI-generated images from Stable Diffusion, DALL-E, Midjourney, etc.")
        
        # Create placeholder images (in practice, these would be real AI-generated images)
        from PIL import Image
        import numpy as np
        
        for i in range(num_samples):
            # Create a random image as placeholder
            img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            img.save(ai_dir / f"ai_sample_{i:04d}.jpg")
        
        print(f"Created sample AI dataset at {ai_dir}")
        return ai_dir


class DatasetOrganizer:
    """
    Utility class for organizing downloaded datasets into the required structure.
    """
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
    
    def organize_dataset(
        self,
        real_images_dir: Path,
        ai_images_dir: Path,
        output_dir: str = "data/processed"
    ) -> Path:
        """
        Organize datasets into the required structure for training.
        
        Args:
            real_images_dir: Directory containing real images
            ai_images_dir: Directory containing AI-generated images
            output_dir: Output directory for organized dataset
            
        Returns:
            Path to organized dataset
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create class directories
        real_dir = output_path / "real"
        ai_dir = output_path / "ai"
        real_dir.mkdir(exist_ok=True)
        ai_dir.mkdir(exist_ok=True)
        
        # Copy real images
        print("Organizing real images...")
        self._copy_images(real_images_dir, real_dir, "real")
        
        # Copy AI images
        print("Organizing AI-generated images...")
        self._copy_images(ai_images_dir, ai_dir, "ai")
        
        # Create metadata
        self._create_metadata(output_path)
        
        print(f"Dataset organized at {output_path}")
        return output_path
    
    def _copy_images(self, source_dir: Path, target_dir: Path, class_name: str) -> None:
        """Copy images from source to target directory."""
        import shutil
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        copied_count = 0
        
        for img_path in source_dir.rglob('*'):
            if img_path.is_file() and img_path.suffix.lower() in image_extensions:
                target_path = target_dir / f"{class_name}_{copied_count:06d}{img_path.suffix}"
                shutil.copy2(img_path, target_path)
                copied_count += 1
        
        print(f"Copied {copied_count} {class_name} images")
    
    def _create_metadata(self, dataset_dir: Path) -> None:
        """Create metadata file for the dataset."""
        metadata = {
            "dataset_info": {
                "name": "AI Image Detection Dataset",
                "description": "Dataset for detecting AI-generated images",
                "created": str(Path.cwd()),
                "classes": ["real", "ai"]
            },
            "statistics": {
                "real_images": len(list((dataset_dir / "real").glob("*.jpg"))),
                "ai_images": len(list((dataset_dir / "ai").glob("*.jpg")))
            }
        }
        
        metadata_path = dataset_dir / "dataset_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Created metadata at {metadata_path}")


def setup_sample_dataset() -> Path:
    """
    Set up a sample dataset for testing the system.
    
    Returns:
        Path to the organized dataset
    """
    print("Setting up sample dataset...")
    
    # Download real images
    real_downloader = RealImageDownloader()
    real_datasets = real_downloader.download_sample_datasets()
    
    # Create AI images
    ai_downloader = AIImageDownloader()
    ai_dataset = ai_downloader.create_sample_ai_dataset(num_samples=1000)
    
    # Organize dataset
    organizer = DatasetOrganizer()
    
    # Use the first available real dataset
    real_dataset_path = list(real_datasets.values())[0] if real_datasets else None
    
    if real_dataset_path:
        organized_dataset = organizer.organize_dataset(
            real_dataset_path,
            ai_dataset,
            "data/processed"
        )
        return organized_dataset
    else:
        print("Warning: No real datasets downloaded. Creating AI-only dataset.")
        return ai_dataset


if __name__ == "__main__":
    # Example usage
    dataset_path = setup_sample_dataset()
    print(f"Sample dataset ready at: {dataset_path}")
