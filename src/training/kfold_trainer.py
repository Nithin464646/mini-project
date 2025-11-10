"""
K-fold cross-validation training pipeline for AI-generated image detection.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.utils.data.dataset import Dataset
from typing import cast, Sized
import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold
from typing import Dict, Any, Optional, List, Tuple, cast, Callable
from pathlib import Path
import json
import time
from tqdm import tqdm
import os

from .trainer import ModelTrainer, train_model
from ..models.cnn_models import create_model, get_model_info
from ..evaluation.metrics import calculate_metrics, MetricsTracker


class KFoldTrainer:
    """
    K-fold cross-validation trainer for robust model evaluation.
    """
    
    def __init__(
        self,
        model_type: str = 'custom',
        model_config: Optional[Dict[str, Any]] = None,
        k_folds: int = 5,
        device: str = 'auto',
        save_dir: str = 'models',
        log_dir: str = 'logs',
        use_stratified: bool = True,
        random_state: int = 42
    ):
        """
        Initialize K-fold trainer.
        
        Args:
            model_type: Type of model to train
            model_config: Model configuration
            k_folds: Number of folds for cross-validation
            device: Device to train on
            save_dir: Directory to save models
            log_dir: Directory for logs
            use_stratified: Whether to use stratified k-fold
            random_state: Random state for reproducibility
        """
        self.model_type = model_type
        self.model_config = model_config or {}
        self.k_folds = k_folds
        self.device = device
        self.save_dir = Path(save_dir)
        self.log_dir = Path(log_dir)
        self.use_stratified = use_stratified
        self.random_state = random_state
        
        # Create directories
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize cross-validation
        if use_stratified:
            self.kfold = StratifiedKFold(
                n_splits=k_folds,
                shuffle=True,
                random_state=random_state
            )
        else:
            self.kfold = KFold(
                n_splits=k_folds,
                shuffle=True,
                random_state=random_state
            )
        
        # Results storage
        self.fold_results = []
        self.ensemble_models = []
        self.best_models = []
        
        print(f"K-fold trainer initialized:")
        print(f"  Model type: {model_type}")
        print(f"  K-folds: {k_folds}")
        print(f"  Stratified: {use_stratified}")
        print(f"  Random state: {random_state}")
    
    def prepare_dataset(
        self,
        dataset: Dataset,
        labels: Optional[List[int]] = None
    ) -> Tuple[List[int], List[int]]:
        """
        Prepare dataset for k-fold cross-validation.
        
        Args:
            dataset: Dataset object
            labels: Optional labels for stratified splitting
            
        Returns:
            Tuple of (indices, labels)
        """
        if labels is None:
            # Extract labels from dataset
            labels = []
            # Cast to ensure type checker knows dataset has __len__
            sized_dataset = cast(Sized, dataset)
            dataset_length: int = len(sized_dataset)
            for i in range(dataset_length):
                _, label = dataset[i]
                labels.append(label)
        
        # Create indices
        sized_dataset = cast(Sized, dataset)
        indices = list(range(len(sized_dataset)))
        
        return indices, labels
    
    def train_fold(
        self,
        train_indices: List[int],
        val_indices: List[int],
        dataset: Dataset,
        fold: int,
        training_config: Optional[Dict[str, Any]] = None,
        experiment_name: str = 'kfold_experiment'
    ) -> Dict[str, Any]:
        """
        Train a single fold.
        
        Args:
            train_indices: Training indices
            val_indices: Validation indices
            dataset: Full dataset
            fold: Current fold number
            training_config: Training configuration
            experiment_name: Experiment name
            
        Returns:
            Fold training results
        """
        print(f"\n{'='*50}")
        print(f"Training Fold {fold + 1}/{self.k_folds}")
        print(f"{'='*50}")
        
        # Create fold-specific directories
        fold_save_dir = self.save_dir / f"fold_{fold}"
        fold_log_dir = self.log_dir / f"fold_{fold}"
        fold_save_dir.mkdir(parents=True, exist_ok=True)
        fold_log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subset datasets
        train_subset = Subset(dataset, train_indices)
        val_subset = Subset(dataset, val_indices)
        
        # Create data loaders
        train_loader = DataLoader(
            train_subset,
            batch_size=training_config.get('batch_size', 32) if training_config else 32,
            shuffle=True,
            num_workers=training_config.get('num_workers', 4) if training_config else 4,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_subset,
            batch_size=training_config.get('batch_size', 32) if training_config else 32,
            shuffle=False,
            num_workers=training_config.get('num_workers', 4) if training_config else 4,
            pin_memory=True
        )
        
        # Create trainer for this fold
        trainer = ModelTrainer(
            model_type=self.model_type,
            model_config=self.model_config,
            device=self.device,
            save_dir=str(fold_save_dir),
            log_dir=str(fold_log_dir)
        )
        
        # Setup training
        if training_config:
            trainer.setup_training(**training_config)
        
        # Train model
        fold_experiment_name = f"{experiment_name}_fold_{fold}"
        train_args = training_config.copy() if training_config else {}
        if 'batch_size' in train_args:
            del train_args['batch_size']
        if 'num_workers' in train_args:
            del train_args['num_workers']
            
        results = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            experiment_name=fold_experiment_name,
            **train_args
        )
        
        # Store fold results
        fold_result = {
            'fold': fold,
            'train_indices': train_indices,
            'val_indices': val_indices,
            'best_accuracy': results['best_accuracy'],
            'total_epochs': results['total_epochs'],
            'training_time': results['training_time'],
            'training_history': results['training_history'],
            'model_path': fold_save_dir / f'best_model_{fold_experiment_name}.pth'
        }
        
        # Store best model path
        self.best_models.append(fold_result['model_path'])
        
        print(f"Fold {fold + 1} completed:")
        print(f"  Best accuracy: {results['best_accuracy']:.4f}")
        print(f"  Training time: {results['training_time']:.2f}s")
        print(f"  Model saved to: {fold_result['model_path']}")
        
        return fold_result
    
    def cross_validate(
        self,
        dataset: Dataset,
        labels: Optional[List[int]] = None,
        training_config: Optional[Dict[str, Any]] = None,
        experiment_name: str = 'kfold_experiment'
    ) -> Dict[str, Any]:
        """
        Perform k-fold cross-validation.
        
        Args:
            dataset: Dataset for training
            labels: Optional labels for stratified splitting
            training_config: Training configuration
            experiment_name: Experiment name
            
        Returns:
            Cross-validation results
        """
        # Default training config
        if training_config is None:
            training_config = {
                'learning_rate': 1e-4,
                'weight_decay': 1e-4,
                'optimizer_type': 'adamw',
                'scheduler_type': 'cosine',
                'criterion_type': 'cross_entropy',
                'num_epochs': 50,
                'save_best': True,
                'early_stopping_patience': 15,
                'batch_size': 32,
                'num_workers': 4
            }
        
        # Prepare dataset
        indices, labels = self.prepare_dataset(dataset, labels)
        
        print(f"Starting {self.k_folds}-fold cross-validation...")
        print(f"Total samples: {len(indices)}")
        print(f"Training configuration: {training_config}")
        
        # Perform k-fold cross-validation
        fold_start_time = time.time()
        
        for fold, (train_indices, val_indices) in enumerate(self.kfold.split(indices, labels)):
            # Convert numpy arrays to lists
            train_indices_list = train_indices.tolist() if hasattr(train_indices, 'tolist') else list(train_indices)
            val_indices_list = val_indices.tolist() if hasattr(val_indices, 'tolist') else list(val_indices)
            
            # Train fold
            fold_result = self.train_fold(
                train_indices=train_indices_list,
                val_indices=val_indices_list,
                dataset=dataset,
                fold=fold,
                training_config=training_config,
                experiment_name=experiment_name
            )
            
            self.fold_results.append(fold_result)
        
        # Calculate cross-validation statistics
        total_time = time.time() - fold_start_time
        cv_results = self._calculate_cv_statistics()
        
        # Save cross-validation results
        self._save_cv_results(cv_results, experiment_name)
        
        print(f"\n{'='*60}")
        print(f"K-FOLD CROSS-VALIDATION COMPLETED")
        print(f"{'='*60}")
        print(f"Total time: {total_time:.2f}s")
        print(f"Mean accuracy: {cv_results['mean_accuracy']:.4f} ± {cv_results['std_accuracy']:.4f}")
        print(f"Mean F1-score: {cv_results['mean_f1']:.4f} ± {cv_results['std_f1']:.4f}")
        print(f"Mean AUC: {cv_results['mean_auc']:.4f} ± {cv_results['std_auc']:.4f}")
        
        return cv_results
    
    def _calculate_cv_statistics(self) -> Dict[str, Any]:
        """Calculate cross-validation statistics."""
        accuracies = [result['best_accuracy'] for result in self.fold_results]
        training_times = [result['training_time'] for result in self.fold_results]
        epochs = [result['total_epochs'] for result in self.fold_results]
        
        # Calculate statistics
        cv_stats = {
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'min_accuracy': np.min(accuracies),
            'max_accuracy': np.max(accuracies),
            'mean_training_time': np.mean(training_times),
            'std_training_time': np.std(training_times),
            'mean_epochs': np.mean(epochs),
            'std_epochs': np.std(epochs),
            'fold_results': self.fold_results,
            'k_folds': self.k_folds,
            'model_type': self.model_type,
            'model_config': self.model_config
        }
        
        # Calculate additional metrics if available
        if 'mean_f1' not in cv_stats:
            cv_stats['mean_f1'] = 0.0
            cv_stats['std_f1'] = 0.0
            cv_stats['mean_auc'] = 0.0
            cv_stats['std_auc'] = 0.0
        
        return cv_stats
    
    def _save_cv_results(self, cv_results: Dict[str, Any], experiment_name: str) -> None:
        """Save cross-validation results."""
        # Save detailed results
        results_path = self.save_dir / f"{experiment_name}_cv_results.json"
        with open(results_path, 'w') as f:
            # Convert numpy types to Python types for JSON serialization
            json_results = self._convert_numpy_types(cv_results)
            json.dump(json_results, f, indent=2)
        
        # Save summary
        summary_path = self.save_dir / f"{experiment_name}_cv_summary.txt"
        with open(summary_path, 'w') as f:
            f.write(f"K-Fold Cross-Validation Results\n")
            f.write(f"{'='*40}\n")
            f.write(f"Model Type: {cv_results['model_type']}\n")
            f.write(f"K-Folds: {cv_results['k_folds']}\n")
            f.write(f"Mean Accuracy: {cv_results['mean_accuracy']:.4f} ± {cv_results['std_accuracy']:.4f}\n")
            f.write(f"Min Accuracy: {cv_results['min_accuracy']:.4f}\n")
            f.write(f"Max Accuracy: {cv_results['max_accuracy']:.4f}\n")
            f.write(f"Mean Training Time: {cv_results['mean_training_time']:.2f}s\n")
            f.write(f"Mean Epochs: {cv_results['mean_epochs']:.1f}\n")
            f.write(f"\nFold Results:\n")
            for i, result in enumerate(cv_results['fold_results']):
                f.write(f"  Fold {i+1}: Accuracy = {result['best_accuracy']:.4f}, "
                       f"Time = {result['training_time']:.2f}s, "
                       f"Epochs = {result['total_epochs']}\n")
        
        print(f"Results saved to {results_path}")
        print(f"Summary saved to {summary_path}")
    
    def _convert_numpy_types(self, obj):
        """Convert numpy types to Python types for JSON serialization."""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        else:
            return obj
    
    def create_ensemble_model(
        self,
        test_loader: DataLoader,
        ensemble_method: str = 'voting',
        weights: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Create ensemble model from k-fold trained models.
        
        Args:
            test_loader: Test data loader
            ensemble_method: Ensemble method ('voting', 'averaging')
            weights: Optional weights for ensemble
            
        Returns:
            Ensemble evaluation results
        """
        if not self.best_models:
            raise ValueError("No trained models found. Run cross_validate first.")
        
        print(f"Creating ensemble model with {len(self.best_models)} models...")
        
        # Load all models
        models = []
        for model_path in self.best_models:
            if model_path.exists():
                model = create_model(self.model_type, self.model_config)
                checkpoint = torch.load(model_path, map_location=self.device)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.to(self.device)
                model.eval()
                models.append(model)
            else:
                print(f"Warning: Model not found at {model_path}")
        
        if not models:
            raise ValueError("No valid models found for ensemble.")
        
        # Set default weights
        if weights is None:
            weights = [1.0] * len(models)
        else:
            weights = weights[:len(models)]
        
        # Normalize weights
        weights_array = np.array(weights)
        weights_normalized = weights_array / np.sum(weights_array)
        weights_list: List[float] = weights_normalized.tolist()
        
        # Evaluate ensemble
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc="Ensemble Evaluation"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Get predictions from all models
                model_predictions = []
                model_probabilities = []
                
                for model in models:
                    outputs = model(images)
                    # Explicitly convert outputs to torch.Tensor for type checker
                    outputs_tensor = cast(torch.Tensor, outputs)
                    probabilities = torch.softmax(outputs_tensor, dim=1)
                    predictions = torch.argmax(probabilities, dim=1)
                    
                    model_predictions.append(predictions.cpu().numpy())
                    model_probabilities.append(probabilities.cpu().numpy())
                
                # Ensemble prediction
                if ensemble_method == 'voting':
                    # Weighted voting
                    ensemble_probs = np.zeros((images.size(0), 2))
                    for i, (preds, probs) in enumerate(zip(model_predictions, model_probabilities)):
                        weight = weights_list[i]
                        for j in range(images.size(0)):
                            ensemble_probs[j, preds[j]] += weight
                    
                    ensemble_predictions = np.argmax(ensemble_probs, axis=1)
                    ensemble_probabilities = ensemble_probs
                
                elif ensemble_method == 'averaging':
                    # Average probabilities
                    ensemble_probabilities = np.mean(model_probabilities, axis=0)
                    ensemble_predictions = np.argmax(ensemble_probabilities, axis=1)
                else:
                    # Default case to ensure variables are always defined
                    ensemble_probabilities = np.zeros((1, 2))
                    ensemble_predictions = np.zeros(1)
                
                all_predictions.extend(ensemble_predictions)
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(ensemble_probabilities)
        
        # Calculate ensemble metrics
        ensemble_metrics = calculate_metrics(all_labels, all_predictions, all_probabilities)
        
        print(f"Ensemble Results:")
        print(f"  Accuracy: {ensemble_metrics['accuracy']:.4f}")
        print(f"  Precision: {ensemble_metrics['precision']:.4f}")
        print(f"  Recall: {ensemble_metrics['recall']:.4f}")
        print(f"  F1-Score: {ensemble_metrics['f1_score']:.4f}")
        print(f"  AUC: {ensemble_metrics['auc']:.4f}")
        
        return {
            'ensemble_metrics': ensemble_metrics,
            'num_models': len(models),
            'ensemble_method': ensemble_method,
            'weights': weights_list
        }
    
    def get_best_fold_model(self) -> str:
        """Get the path to the best performing fold model."""
        if not self.fold_results:
            raise ValueError("No fold results available. Run cross_validate first.")
        
        best_fold = max(self.fold_results, key=lambda x: x['best_accuracy'])
        return str(best_fold['model_path'])


def perform_kfold_cross_validation(
    dataset,
    model_type: str = 'custom',
    model_config: Optional[Dict[str, Any]] = None,
    training_config: Optional[Dict[str, Any]] = None,
    k_folds: int = 5,
    use_stratified: bool = True,
    experiment_name: str = 'kfold_experiment',
    **kwargs
) -> KFoldTrainer:
    """
    Perform k-fold cross-validation with given configuration.
    
    Args:
        dataset: Dataset for training
        model_type: Type of model
        model_config: Model configuration
        training_config: Training configuration
        k_folds: Number of folds
        use_stratified: Whether to use stratified k-fold
        experiment_name: Experiment name
        **kwargs: Additional arguments
        
    Returns:
        KFoldTrainer instance with results
    """
    # Create k-fold trainer
    kfold_trainer = KFoldTrainer(
        model_type=model_type,
        model_config=model_config,
        k_folds=k_folds,
        use_stratified=use_stratified,
        **kwargs
    )
    
    # Perform cross-validation
    cv_results = kfold_trainer.cross_validate(
        dataset=dataset,
        training_config=training_config,
        experiment_name=experiment_name
    )
    
    return kfold_trainer


if __name__ == "__main__":
    # Example usage
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    
    # Create dummy data
    batch_size = 32
    num_samples = 1000
    
    # Generate random data with some class imbalance
    images = torch.randn(num_samples, 3, 224, 224)
    labels = torch.randint(0, 2, (num_samples,))
    
    # Create dataset
    dataset = TensorDataset(images, labels)
    
    # Perform k-fold cross-validation
    kfold_trainer = perform_kfold_cross_validation(
        dataset=dataset,
        model_type='custom',
        k_folds=3,  # Use 3 folds for quick testing
        training_config={
            'num_epochs': 5,  # Quick training for testing
            'learning_rate': 1e-3,
            'batch_size': 32
        },
        experiment_name='test_kfold'
    )
    
    print("K-fold cross-validation completed!")
    print(f"Best fold model: {kfold_trainer.get_best_fold_model()}")
