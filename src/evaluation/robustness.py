"""
Robustness testing module for evaluating model performance under various conditions.
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
from typing import Dict, Any, List, Optional, Tuple, Union, Callable, cast
from pathlib import Path
import json
import time
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from ..models.classifier import AIImageClassifier
from ..utils.preprocessing import (
    apply_noise, apply_blur, apply_compression, resize_image,
    convert_color_space, augment_image
)
from .metrics import calculate_metrics, generate_evaluation_report
from torch.utils.data import Dataset
from typing import cast, Sized


class RobustnessTester:
    """
    Comprehensive robustness testing for AI image detection models.
    """
    
    def __init__(
        self,
        classifier: AIImageClassifier,
        test_loader: torch.utils.data.DataLoader,
        device: str = 'auto'
    ):
        """
        Initialize robustness tester.
        
        Args:
            classifier: Trained classifier
            test_loader: Test data loader
            device: Device to run on
        """
        self.classifier = classifier
        self.test_loader = test_loader
        self.device = device
        
        # Results storage
        self.robustness_results = {}
        
        # Cast dataset to Dataset type for type checker
        dataset = cast(Sized, test_loader.dataset)
        dataset_size: int = len(dataset) if hasattr(dataset, '__len__') else 0
        print(f"Robustness tester initialized with {dataset_size if dataset_size > 0 else 'unknown'} test samples")
    
    def test_noise_robustness(
        self,
        noise_types: List[str] = ['gaussian', 'salt_pepper', 'poisson'],
        noise_intensities: List[float] = [0.01, 0.05, 0.1, 0.2, 0.5],
        save_results: bool = True,
        save_dir: str = 'robustness_results'
    ) -> Dict[str, Any]:
        """
        Test model robustness to various types of noise.
        
        Args:
            noise_types: Types of noise to test
            noise_intensities: Noise intensity levels
            save_results: Whether to save results
            save_dir: Directory to save results
            
        Returns:
            Noise robustness results
        """
        print("Testing noise robustness...")
        
        results = {
            'noise_types': noise_types,
            'noise_intensities': noise_intensities,
            'results': {}
        }
        
        for noise_type in noise_types:
            print(f"  Testing {noise_type} noise...")
            noise_results = {}
            
            for intensity in noise_intensities:
                print(f"    Intensity: {intensity}")
                
                # Apply noise to test set
                noisy_predictions = []
                noisy_labels = []
                noisy_probabilities = []
                
                for images, labels in tqdm(self.test_loader, desc=f"{noise_type} {intensity}"):
                    # Convert to numpy for noise application
                    images_np = images.numpy().transpose(0, 2, 3, 1)
                    images_np = (images_np * 255).astype(np.uint8)
                    
                    # Apply noise
                    noisy_images = []
                    for img in images_np:
                        noisy_img = apply_noise(img, noise_type, intensity)
                        noisy_images.append(noisy_img)
                    
                    # Convert back to tensor
                    noisy_images = np.array(noisy_images)
                    noisy_images = noisy_images.astype(np.float32) / 255.0
                    noisy_images = torch.from_numpy(noisy_images).permute(0, 3, 1, 2)
                    
                    # Get predictions
                    with torch.no_grad():
                        if self.classifier.model is None:
                            raise ValueError("Model is not initialized")
                        outputs = self.classifier.model(noisy_images.to(self.device))
                        # Explicitly convert outputs to torch.Tensor for type checker
                        outputs_tensor = cast(torch.Tensor, outputs)
                        probabilities = torch.softmax(outputs_tensor, dim=1)
                        predictions = torch.argmax(probabilities, dim=1)
                    
                    noisy_predictions.extend(predictions.cpu().numpy())
                    noisy_labels.extend(labels.numpy())
                    noisy_probabilities.extend(probabilities.cpu().numpy())
                
                # Calculate metrics
                metrics = calculate_metrics(noisy_labels, noisy_predictions, noisy_probabilities)
                noise_results[intensity] = metrics
            
            results['results'][noise_type] = noise_results
        
        self.robustness_results['noise'] = results
        
        if save_results:
            self._save_robustness_results(results, 'noise_robustness', save_dir)
        
        return results
    
    def test_blur_robustness(
        self,
        blur_types: List[str] = ['gaussian', 'motion', 'box'],
        kernel_sizes: List[int] = [3, 5, 7, 9, 11],
        save_results: bool = True,
        save_dir: str = 'robustness_results'
    ) -> Dict[str, Any]:
        """
        Test model robustness to various types of blur.
        
        Args:
            blur_types: Types of blur to test
            kernel_sizes: Blur kernel sizes
            save_results: Whether to save results
            save_dir: Directory to save results
            
        Returns:
            Blur robustness results
        """
        print("Testing blur robustness...")
        
        results = {
            'blur_types': blur_types,
            'kernel_sizes': kernel_sizes,
            'results': {}
        }
        
        for blur_type in blur_types:
            print(f"  Testing {blur_type} blur...")
            blur_results = {}
            
            for kernel_size in kernel_sizes:
                print(f"    Kernel size: {kernel_size}")
                
                # Apply blur to test set
                blurred_predictions = []
                blurred_labels = []
                blurred_probabilities = []
                
                for images, labels in tqdm(self.test_loader, desc=f"{blur_type} {kernel_size}"):
                    # Convert to numpy for blur application
                    images_np = images.numpy().transpose(0, 2, 3, 1)
                    images_np = (images_np * 255).astype(np.uint8)
                    
                    # Apply blur
                    blurred_images = []
                    for img in images_np:
                        blurred_img = apply_blur(img, blur_type, kernel_size)
                        blurred_images.append(blurred_img)
                    
                    # Convert back to tensor
                    blurred_images = np.array(blurred_images)
                    blurred_images = blurred_images.astype(np.float32) / 255.0
                    blurred_images = torch.from_numpy(blurred_images).permute(0, 3, 1, 2)
                    
                    # Get predictions
                    with torch.no_grad():
                        if self.classifier.model is None:
                            raise ValueError("Model is not initialized")
                        outputs = self.classifier.model(blurred_images.to(self.device))
                        # Explicitly convert outputs to torch.Tensor for type checker
                        outputs_tensor = cast(torch.Tensor, outputs)
                        probabilities = torch.softmax(outputs_tensor, dim=1)
                        predictions = torch.argmax(probabilities, dim=1)
                    
                    blurred_predictions.extend(predictions.cpu().numpy())
                    blurred_labels.extend(labels.numpy())
                    blurred_probabilities.extend(probabilities.cpu().numpy())
                
                # Calculate metrics
                metrics = calculate_metrics(blurred_labels, blurred_predictions, blurred_probabilities)
                blur_results[kernel_size] = metrics
            
            results['results'][blur_type] = blur_results
        
        self.robustness_results['blur'] = results
        
        if save_results:
            self._save_robustness_results(results, 'blur_robustness', save_dir)
        
        return results
    
    def test_compression_robustness(
        self,
        quality_levels: List[int] = [95, 90, 80, 70, 60, 50, 40, 30, 20, 10],
        save_results: bool = True,
        save_dir: str = 'robustness_results'
    ) -> Dict[str, Any]:
        """
        Test model robustness to JPEG compression.
        
        Args:
            quality_levels: JPEG quality levels to test
            save_results: Whether to save results
            save_dir: Directory to save results
            
        Returns:
            Compression robustness results
        """
        print("Testing compression robustness...")
        
        results = {
            'quality_levels': quality_levels,
            'results': {}
        }
        
        for quality in quality_levels:
            print(f"  Testing quality level: {quality}")
            
            # Apply compression to test set
            compressed_predictions = []
            compressed_labels = []
            compressed_probabilities = []
            
            for images, labels in tqdm(self.test_loader, desc=f"Quality {quality}"):
                # Convert to numpy for compression
                images_np = images.numpy().transpose(0, 2, 3, 1)
                images_np = (images_np * 255).astype(np.uint8)
                
                # Apply compression
                compressed_images = []
                for img in images_np:
                    compressed_img = apply_compression(img, quality)
                    compressed_images.append(compressed_img)
                
                # Convert back to tensor
                compressed_images = np.array(compressed_images)
                compressed_images = compressed_images.astype(np.float32) / 255.0
                compressed_images = torch.from_numpy(compressed_images).permute(0, 3, 1, 2)
                
                # Get predictions
                with torch.no_grad():
                    if self.classifier.model is None:
                        raise ValueError("Model is not initialized")
                    outputs = self.classifier.model(compressed_images.to(self.device))
                    # Explicitly convert outputs to torch.Tensor for type checker
                    outputs_tensor = cast(torch.Tensor, outputs)
                    probabilities = torch.softmax(outputs_tensor, dim=1)
                    predictions = torch.argmax(probabilities, dim=1)
                
                compressed_predictions.extend(predictions.cpu().numpy())
                compressed_labels.extend(labels.numpy())
                compressed_probabilities.extend(probabilities.cpu().numpy())
            
            # Calculate metrics
            metrics = calculate_metrics(compressed_labels, compressed_predictions, compressed_probabilities)
            results['results'][quality] = metrics
        
        self.robustness_results['compression'] = results
        
        if save_results:
            self._save_robustness_results(results, 'compression_robustness', save_dir)
        
        return results
    
    def test_resize_robustness(
        self,
        target_sizes: List[Tuple[int, int]] = [(64, 64), (128, 128), (256, 256), (512, 512)],
        interpolation_methods: List[int] = [cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC],
        save_results: bool = True,
        save_dir: str = 'robustness_results'
    ) -> Dict[str, Any]:
        """
        Test model robustness to image resizing.
        
        Args:
            target_sizes: Target sizes to test
            interpolation_methods: Interpolation methods
            save_results: Whether to save results
            save_dir: Directory to save results
            
        Returns:
            Resize robustness results
        """
        print("Testing resize robustness...")
        
        results = {
            'target_sizes': target_sizes,
            'interpolation_methods': interpolation_methods,
            'results': {}
        }
        
        for size in target_sizes:
            print(f"  Testing size: {size}")
            size_results = {}
            
            for method in interpolation_methods:
                method_name = {
                    cv2.INTER_NEAREST: 'nearest',
                    cv2.INTER_LINEAR: 'linear',
                    cv2.INTER_CUBIC: 'cubic'
                }[method]
                
                print(f"    Method: {method_name}")
                
                # Apply resize to test set
                resized_predictions = []
                resized_labels = []
                resized_probabilities = []
                
                for images, labels in tqdm(self.test_loader, desc=f"Size {size} {method_name}"):
                    # Convert to numpy for resize
                    images_np = images.numpy().transpose(0, 2, 3, 1)
                    images_np = (images_np * 255).astype(np.uint8)
                    
                    # Apply resize
                    resized_images = []
                    for img in images_np:
                        resized_img = cv2.resize(img, (size[1], size[0]), interpolation=method)
                        # Resize back to original size for model input
                        resized_img = cv2.resize(resized_img, (224, 224), interpolation=cv2.INTER_LINEAR)
                        resized_images.append(resized_img)
                    
                    # Convert back to tensor
                    resized_images = np.array(resized_images)
                    resized_images = resized_images.astype(np.float32) / 255.0
                    resized_images = torch.from_numpy(resized_images).permute(0, 3, 1, 2)
                    
                    # Get predictions
                    with torch.no_grad():
                        if self.classifier.model is None:
                            raise ValueError("Model is not initialized")
                        outputs = self.classifier.model(resized_images.to(self.device))
                        # Explicitly convert outputs to torch.Tensor for type checker
                        outputs_tensor = cast(torch.Tensor, outputs)
                        probabilities = torch.softmax(outputs_tensor, dim=1)
                        predictions = torch.argmax(probabilities, dim=1)
                    
                    resized_predictions.extend(predictions.cpu().numpy())
                    resized_labels.extend(labels.numpy())
                    resized_probabilities.extend(probabilities.cpu().numpy())
                
                # Calculate metrics
                metrics = calculate_metrics(resized_labels, resized_predictions, resized_probabilities)
                size_results[method_name] = metrics
            
            results['results'][str(size)] = size_results
        
        self.robustness_results['resize'] = results
        
        if save_results:
            self._save_robustness_results(results, 'resize_robustness', save_dir)
        
        return results
    
    def test_color_space_robustness(
        self,
        color_spaces: List[Tuple[str, str]] = [
            ('rgb', 'hsv'), ('rgb', 'lab'), ('rgb', 'ycbcr'),
            ('rgb', 'gray'), ('rgb', 'xyz')
        ],
        save_results: bool = True,
        save_dir: str = 'robustness_results'
    ) -> Dict[str, Any]:
        """
        Test model robustness to color space conversions.
        
        Args:
            color_spaces: Color space conversions to test
            save_results: Whether to save results
            save_dir: Directory to save results
            
        Returns:
            Color space robustness results
        """
        print("Testing color space robustness...")
        
        results = {
            'color_spaces': color_spaces,
            'results': {}
        }
        
        for from_space, to_space in color_spaces:
            print(f"  Testing {from_space} -> {to_space}")
            
            # Apply color space conversion to test set
            converted_predictions = []
            converted_labels = []
            converted_probabilities = []
            
            for images, labels in tqdm(self.test_loader, desc=f"{from_space}->{to_space}"):
                # Convert to numpy for color space conversion
                images_np = images.numpy().transpose(0, 2, 3, 1)
                images_np = (images_np * 255).astype(np.uint8)
                
                # Apply color space conversion
                converted_images = []
                for img in images_np:
                    try:
                        if to_space == 'gray':
                            converted_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                            converted_img = cv2.cvtColor(converted_img, cv2.COLOR_GRAY2RGB)
                        else:
                            converted_img = convert_color_space(img, from_space, to_space)
                            # Convert back to RGB for model input
                            if to_space == 'hsv':
                                converted_img = cv2.cvtColor(converted_img, cv2.COLOR_HSV2RGB)
                            elif to_space == 'lab':
                                converted_img = cv2.cvtColor(converted_img, cv2.COLOR_LAB2RGB)
                            elif to_space == 'ycbcr':
                                converted_img = cv2.cvtColor(converted_img, cv2.COLOR_YCrCb2RGB)
                            elif to_space == 'xyz':
                                converted_img = cv2.cvtColor(converted_img, cv2.COLOR_XYZ2RGB)
                    except:
                        # If conversion fails, use original image
                        converted_img = img
                    
                    converted_images.append(converted_img)
                
                # Convert back to tensor
                converted_images = np.array(converted_images)
                converted_images = converted_images.astype(np.float32) / 255.0
                converted_images = torch.from_numpy(converted_images).permute(0, 3, 1, 2)
                
                # Get predictions
                with torch.no_grad():
                    if self.classifier.model is None:
                        raise ValueError("Model is not initialized")
                    outputs = self.classifier.model(converted_images.to(self.device))
                    # Explicitly convert outputs to torch.Tensor for type checker
                    outputs_tensor = cast(torch.Tensor, outputs)
                    probabilities = torch.softmax(outputs_tensor, dim=1)
                    predictions = torch.argmax(probabilities, dim=1)
                
                converted_predictions.extend(predictions.cpu().numpy())
                converted_labels.extend(labels.numpy())
                converted_probabilities.extend(probabilities.cpu().numpy())
            
            # Calculate metrics
            metrics = calculate_metrics(converted_labels, converted_predictions, converted_probabilities)
            results['results'][f"{from_space}_to_{to_space}"] = metrics
        
        self.robustness_results['color_space'] = results
        
        if save_results:
            self._save_robustness_results(results, 'color_space_robustness', save_dir)
        
        return results
    
    def test_adversarial_robustness(
        self,
        epsilon_values: List[float] = [0.01, 0.05, 0.1, 0.2, 0.3],
        attack_method: str = 'fgsm',
        save_results: bool = True,
        save_dir: str = 'robustness_results'
    ) -> Dict[str, Any]:
        """
        Test model robustness to adversarial attacks.
        
        Args:
            epsilon_values: Attack strength values
            attack_method: Adversarial attack method
            save_results: Whether to save results
            save_dir: Directory to save results
            
        Returns:
            Adversarial robustness results
        """
        print("Testing adversarial robustness...")
        
        results = {
            'epsilon_values': epsilon_values,
            'attack_method': attack_method,
            'results': {}
        }
        
        for epsilon in epsilon_values:
            print(f"  Testing epsilon: {epsilon}")
            
            # Apply adversarial attack to test set
            adversarial_predictions = []
            adversarial_labels = []
            adversarial_probabilities = []
            
            for images, labels in tqdm(self.test_loader, desc=f"Epsilon {epsilon}"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Generate adversarial examples
                adversarial_images = self._generate_adversarial_examples(
                    images, labels, epsilon, attack_method
                )
                
                # Get predictions
                with torch.no_grad():
                    if self.classifier.model is None:
                        raise ValueError("Model is not initialized")
                    outputs = self.classifier.model(adversarial_images)
                    # Explicitly convert outputs to torch.Tensor for type checker
                    outputs_tensor = cast(torch.Tensor, outputs)
                    probabilities = torch.softmax(outputs_tensor, dim=1)
                    predictions = torch.argmax(probabilities, dim=1)
                
                adversarial_predictions.extend(predictions.cpu().numpy())
                adversarial_labels.extend(labels.cpu().numpy())
                adversarial_probabilities.extend(probabilities.cpu().numpy())
            
            # Calculate metrics
            metrics = calculate_metrics(adversarial_labels, adversarial_predictions, adversarial_probabilities)
            results['results'][epsilon] = metrics
        
        self.robustness_results['adversarial'] = results
        
        if save_results:
            self._save_robustness_results(results, 'adversarial_robustness', save_dir)
        
        return results
    
    def _generate_adversarial_examples(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        epsilon: float,
        attack_method: str
    ) -> torch.Tensor:
        """
        Generate adversarial examples using specified attack method.
        
        Args:
            images: Input images
            labels: True labels
            epsilon: Attack strength
            attack_method: Attack method
            
        Returns:
            Adversarial examples
        """
        images.requires_grad = True
        
        if attack_method == 'fgsm':
            # Fast Gradient Sign Method
            if self.classifier.model is None:
                raise ValueError("Model is not initialized")
            outputs = self.classifier.model(images)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            
            # Generate adversarial examples
            if images.grad is not None:
                adversarial_images = images + epsilon * images.grad.sign()
            else:
                adversarial_images = images
            adversarial_images = torch.clamp(adversarial_images, 0, 1)
        
        else:
            # Default: no attack
            adversarial_images = images
        
        return adversarial_images.detach()
    
    def run_comprehensive_robustness_test(
        self,
        save_dir: str = 'robustness_results',
        include_tests: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Run comprehensive robustness testing.
        
        Args:
            save_dir: Directory to save results
            include_tests: List of tests to include
            
        Returns:
            Comprehensive robustness results
        """
        if include_tests is None:
            include_tests = ['noise', 'blur', 'compression', 'resize', 'color_space']
        
        print("Running comprehensive robustness testing...")
        print(f"Including tests: {include_tests}")
        
        comprehensive_results = {
            'test_config': {
                'include_tests': include_tests,
                # Cast dataset to Dataset type for type checker
                'total_samples': len(cast(Sized, self.test_loader.dataset)) if hasattr(self.test_loader.dataset, '__len__') else 0
            },
            'results': {}
        }
        
        # Run individual tests
        if 'noise' in include_tests:
            noise_results = self.test_noise_robustness(save_dir=save_dir)
            comprehensive_results['results']['noise'] = noise_results
        
        if 'blur' in include_tests:
            blur_results = self.test_blur_robustness(save_dir=save_dir)
            comprehensive_results['results']['blur'] = blur_results
        
        if 'compression' in include_tests:
            compression_results = self.test_compression_robustness(save_dir=save_dir)
            comprehensive_results['results']['compression'] = compression_results
        
        if 'resize' in include_tests:
            resize_results = self.test_resize_robustness(save_dir=save_dir)
            comprehensive_results['results']['resize'] = resize_results
        
        if 'color_space' in include_tests:
            color_results = self.test_color_space_robustness(save_dir=save_dir)
            comprehensive_results['results']['color_space'] = color_results
        
        if 'adversarial' in include_tests:
            adversarial_results = self.test_adversarial_robustness(save_dir=save_dir)
            comprehensive_results['results']['adversarial'] = adversarial_results
        
        # Save comprehensive results
        self._save_comprehensive_results(comprehensive_results, save_dir)
        
        return comprehensive_results
    
    def _save_robustness_results(
        self,
        results: Dict[str, Any],
        test_name: str,
        save_dir: str
    ) -> None:
        """Save robustness test results."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save JSON results
        json_path = save_path / f"{test_name}_results.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"{test_name} results saved to {json_path}")
    
    def _save_comprehensive_results(
        self,
        results: Dict[str, Any],
        save_dir: str
    ) -> None:
        """Save comprehensive robustness results."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save JSON results
        json_path = save_path / "comprehensive_robustness_results.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Generate summary report
        summary_path = save_path / "robustness_summary.txt"
        with open(summary_path, 'w') as f:
            f.write("AI-Generated Image Detection - Robustness Test Summary\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Total test samples: {results['test_config']['total_samples']}\n")
            f.write(f"Tests performed: {', '.join(results['test_config']['include_tests'])}\n\n")
            
            for test_name, test_results in results['results'].items():
                f.write(f"{test_name.upper()} ROBUSTNESS:\n")
                f.write("-" * 30 + "\n")
                
                if test_name == 'noise':
                    for noise_type, noise_data in test_results['results'].items():
                        f.write(f"  {noise_type} noise:\n")
                        for intensity, metrics in noise_data.items():
                            f.write(f"    Intensity {intensity}: Accuracy = {metrics['accuracy']:.4f}\n")
                
                elif test_name == 'blur':
                    for blur_type, blur_data in test_results['results'].items():
                        f.write(f"  {blur_type} blur:\n")
                        for kernel_size, metrics in blur_data.items():
                            f.write(f"    Kernel {kernel_size}: Accuracy = {metrics['accuracy']:.4f}\n")
                
                elif test_name == 'compression':
                    for quality, metrics in test_results['results'].items():
                        f.write(f"  Quality {quality}: Accuracy = {metrics['accuracy']:.4f}\n")
                
                f.write("\n")
        
        print(f"Comprehensive robustness results saved to {save_path}")
        print(f"Summary report saved to {summary_path}")


def test_model_robustness(
    classifier: AIImageClassifier,
    test_loader: torch.utils.data.DataLoader,
    save_dir: str = 'robustness_results',
    include_tests: Optional[List[str]] = None
) -> RobustnessTester:
    """
    Test model robustness with given configuration.
    
    Args:
        classifier: Trained classifier
        test_loader: Test data loader
        save_dir: Directory to save results
        include_tests: List of tests to include
        
    Returns:
        RobustnessTester instance with results
    """
    # Create robustness tester
    tester = RobustnessTester(classifier, test_loader)
    
    # Run comprehensive testing
    results = tester.run_comprehensive_robustness_test(
        save_dir=save_dir,
        include_tests=include_tests
    )
    
    return tester


if __name__ == "__main__":
    # Example usage
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    
    # Create dummy data
    batch_size = 32
    num_samples = 100
    
    # Generate random data
    images = torch.randn(num_samples, 3, 224, 224)
    labels = torch.randint(0, 2, (num_samples,))
    
    # Create test dataset
    test_dataset = TensorDataset(images, labels)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Create dummy classifier
    from ..models.cnn_models import create_model
    model = create_model('custom')
    classifier = AIImageClassifier(model_path=None, model_type='custom')
    
    # Test robustness
    tester = test_model_robustness(
        classifier=classifier,
        test_loader=test_loader,
        include_tests=['noise', 'blur']  # Quick test
    )
    
    print("Robustness testing completed!")
