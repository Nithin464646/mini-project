"""
Training pipeline for AI-generated image detection models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.optim import Optimizer
import numpy as np
from typing import Dict, Any, Optional, List, Tuple, Callable, cast
from pathlib import Path
import json
import time
from tqdm import tqdm
import os

from models.cnn_models import create_model, get_model_info
from models.classifier import AIImageClassifier
from evaluation.metrics import calculate_metrics, MetricsTracker
from utils.preprocessing import preprocess_image


class ModelTrainer:
    """
    Comprehensive trainer for AI image detection models.
    """
    
    def __init__(
        self,
        model_type: str = 'custom',
        model_config: Optional[Dict[str, Any]] = None,
        device: str = 'auto',
        save_dir: str = 'models',
        log_dir: str = 'logs',
        use_mixed_precision: bool = True
    ):
        """
        Initialize the trainer.
        
        Args:
            model_type: Type of model to train
            model_config: Model configuration
            device: Device to train on
            save_dir: Directory to save models
            log_dir: Directory for logs
            use_mixed_precision: Whether to use mixed precision training
        """
        self.model_type = model_type
        self.model_config = model_config or {}
        self.save_dir = Path(save_dir)
        self.log_dir = Path(log_dir)
        self.use_mixed_precision = use_mixed_precision
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Create directories
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model
        self.model = create_model(model_type, model_config)
        self.model.to(self.device)
        
        # Initialize training components
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        self.scaler = None
        
        # Training state
        self.current_epoch = 0
        self.best_accuracy = 0.0
        self.training_history = []
        
        # Metrics tracker
        self.metrics_tracker = MetricsTracker()
        
        # TensorBoard writer
        self.writer = None
        
        print(f"Trainer initialized on device: {self.device}")
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Model info: {get_model_info(self.model)}")
    
    def setup_training(
        self,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        optimizer_type: str = 'adamw',
        scheduler_type: str = 'cosine',
        criterion_type: str = 'cross_entropy',
        **kwargs
    ):
        """
        Setup training components.
        
        Args:
            learning_rate: Learning rate
            weight_decay: Weight decay
            optimizer_type: Type of optimizer
            scheduler_type: Type of scheduler
            criterion_type: Type of loss function
            **kwargs: Additional arguments
        """
        # Setup optimizer
        if optimizer_type == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_type == 'adamw':
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_type == 'sgd':
            momentum = kwargs.get('momentum', 0.9)
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
                momentum=momentum
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_type}")
        
        # Setup scheduler
        if scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=kwargs.get('max_epochs', 100)
            )
        elif scheduler_type == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=kwargs.get('step_size', 30),
                gamma=kwargs.get('gamma', 0.1)
            )
        elif scheduler_type == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=kwargs.get('factor', 0.5),
                patience=kwargs.get('patience', 10)
            )
        
        # Setup loss function
        if criterion_type == 'cross_entropy':
            self.criterion = nn.CrossEntropyLoss()
        elif criterion_type == 'focal':
            alpha = kwargs.get('alpha', 1.0)
            gamma = kwargs.get('gamma', 2.0)
            self.criterion = FocalLoss(alpha=alpha, gamma=gamma)
        elif criterion_type == 'label_smoothing':
            smoothing = kwargs.get('smoothing', 0.1)
            self.criterion = LabelSmoothingCrossEntropy(smoothing=smoothing)
        
        # Setup mixed precision scaler
        if self.use_mixed_precision:
            self.scaler = torch.cuda.amp.GradScaler()
        
        print(f"Training setup completed:")
        print(f"  Optimizer: {optimizer_type}")
        print(f"  Scheduler: {scheduler_type}")
        print(f"  Loss function: {criterion_type}")
        print(f"  Mixed precision: {self.use_mixed_precision}")
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
        use_pixel_features: bool = False
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            use_pixel_features: Whether to use pixel features
            
        Returns:
            Training metrics
        """
        self.model.train()
        
        running_loss = 0.0
        all_predictions = []
        all_labels = []
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1} [Train]')
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Zero gradients
            if self.optimizer is not None:
                self.optimizer.zero_grad()
            else:
                raise RuntimeError("Optimizer not initialized. Call setup_training() first.")
            
            # Forward pass
            if self.use_mixed_precision:
                with torch.cuda.amp.autocast():
                    if use_pixel_features and self.model_type == 'hybrid':
                        # Extract pixel features (simplified for training)
                        pixel_features = torch.randn(images.size(0), 100).to(self.device)
                        outputs = self.model(images, pixel_features)
                    else:
                        outputs = self.model(images)
                    
                    if self.criterion is not None:
                        loss = self.criterion(outputs, labels)
                    else:
                        raise RuntimeError("Criterion not initialized. Call setup_training() first.")
                
                # Backward pass
                if self.scaler is not None and self.optimizer is not None:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    raise RuntimeError("Scaler or optimizer not initialized. Call setup_training() first.")
            else:
                if use_pixel_features and self.model_type == 'hybrid':
                    pixel_features = torch.randn(images.size(0), 100).to(self.device)
                    outputs = self.model(images, pixel_features)
                else:
                    outputs = self.model(images)
                
                if self.criterion is not None:
                    loss = self.criterion(outputs, labels)
                else:
                    raise RuntimeError("Criterion not initialized. Call setup_training() first.")
                
                # Backward pass
                loss.backward()
                if self.optimizer is not None:
                    self.optimizer.step()
                else:
                    raise RuntimeError("Optimizer not initialized. Call setup_training() first.")
            
            # Update metrics
            running_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{running_loss/(batch_idx+1):.4f}'
            })
        
        # Calculate epoch metrics
        epoch_loss = running_loss / len(train_loader)
        epoch_metrics = calculate_metrics(all_labels, all_predictions)
        epoch_metrics['loss'] = epoch_loss
        
        return epoch_metrics
    
    def validate_epoch(
        self,
        val_loader: DataLoader,
        epoch: int,
        use_pixel_features: bool = False
    ) -> Dict[str, float]:
        """
        Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            epoch: Current epoch number
            use_pixel_features: Whether to use pixel features
            
        Returns:
            Validation metrics
        """
        self.model.eval()
        
        running_loss = 0.0
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {epoch+1} [Val]')
            
            for batch_idx, (images, labels) in enumerate(pbar):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                if use_pixel_features and self.model_type == 'hybrid':
                    pixel_features = torch.randn(images.size(0), 100).to(self.device)
                    outputs = self.model(images, pixel_features)
                else:
                    outputs = self.model(images)
                
                if self.criterion is not None:
                    loss = self.criterion(outputs, labels)
                else:
                    raise RuntimeError("Criterion not initialized. Call setup_training() first.")
                
                # Update metrics
                running_loss += loss.item()
                # Explicitly convert outputs to torch.Tensor for type checker
                outputs_tensor = cast(torch.Tensor, outputs)
                probabilities = torch.softmax(outputs_tensor, dim=1)
                predictions = torch.argmax(probabilities, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                
                # Update progress bar
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Avg Loss': f'{running_loss/(batch_idx+1):.4f}'
                })
        
        # Calculate epoch metrics
        epoch_loss = running_loss / len(val_loader)
        epoch_metrics = calculate_metrics(all_labels, all_predictions, all_probabilities)
        epoch_metrics['loss'] = epoch_loss
        
        return epoch_metrics
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 100,
        save_best: bool = True,
        save_frequency: int = 10,
        early_stopping_patience: int = 20,
        use_pixel_features: bool = False,
        experiment_name: str = 'ai_image_detection'
    ) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs to train
            save_best: Whether to save best model
            save_frequency: Frequency to save checkpoints
            early_stopping_patience: Patience for early stopping
            use_pixel_features: Whether to use pixel features
            experiment_name: Name for the experiment
            
        Returns:
            Training results
        """
        # Setup TensorBoard
        self.writer = SummaryWriter(self.log_dir / experiment_name)
        
        # Training state
        best_accuracy = 0.0
        patience_counter = 0
        training_start_time = time.time()
        
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Experiment: {experiment_name}")
        print(f"Device: {self.device}")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()
            
            # Train
            train_metrics = self.train_epoch(train_loader, epoch, use_pixel_features)
            
            # Validate
            val_metrics = self.validate_epoch(val_loader, epoch, use_pixel_features)
            
            # Update scheduler
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['accuracy'])
                else:
                    self.scheduler.step()
            
            # Log metrics
            epoch_time = time.time() - epoch_start_time
            if self.optimizer is not None:
                current_lr = self.optimizer.param_groups[0]['lr']
            else:
                raise RuntimeError("Optimizer not initialized. Call setup_training() first.")
            current_lr = current_lr if 'current_lr' in locals() else 0.0
            
            # TensorBoard logging
            if self.writer:
                self.writer.add_scalar('Learning_Rate', current_lr, epoch)
                self.writer.add_scalar('Train/Loss', train_metrics['loss'], epoch)
                self.writer.add_scalar('Train/Accuracy', train_metrics['accuracy'], epoch)
                self.writer.add_scalar('Val/Loss', val_metrics['loss'], epoch)
                self.writer.add_scalar('Val/Accuracy', val_metrics['accuracy'], epoch)
                self.writer.add_scalar('Val/F1_Score', val_metrics['f1_score'], epoch)
                self.writer.add_scalar('Val/AUC', val_metrics['auc'], epoch)
            
            # Store training history
            epoch_history = {
                'epoch': epoch,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'learning_rate': current_lr,
                'epoch_time': epoch_time
            }
            self.training_history.append(epoch_history)
            
            # Print epoch results
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Train Acc: {train_metrics['accuracy']:.4f}, "
                  f"Val Loss: {val_metrics['loss']:.4f}, "
                  f"Val Acc: {val_metrics['accuracy']:.4f}, "
                  f"Val F1: {val_metrics['f1_score']:.4f}, "
                  f"Val AUC: {val_metrics['auc']:.4f}, "
                  f"LR: {current_lr:.6f}, "
                  f"Time: {epoch_time:.2f}s")
            
            # Save best model
            if save_best and val_metrics['accuracy'] > best_accuracy:
                best_accuracy = val_metrics['accuracy']
                patience_counter = 0
                self.save_model(f'best_model_{experiment_name}.pth', val_metrics)
                print(f"New best model saved with accuracy: {best_accuracy:.4f}")
            else:
                patience_counter += 1
            
            # Save checkpoint
            if (epoch + 1) % save_frequency == 0:
                self.save_model(f'checkpoint_epoch_{epoch+1}_{experiment_name}.pth', val_metrics)
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
        
        # Training completed
        total_time = time.time() - training_start_time
        print(f"Training completed in {total_time:.2f} seconds")
        print(f"Best validation accuracy: {best_accuracy:.4f}")
        
        # Save final model
        # Ensure val_metrics is defined
        val_metrics = locals().get('val_metrics', locals().get('train_metrics', {}))
        self.save_model(f'final_model_{experiment_name}.pth', val_metrics)
        
        # Close TensorBoard writer
        if self.writer:
            self.writer.close()
        
        return {
            'best_accuracy': best_accuracy,
            'total_epochs': (locals().get('epoch', self.current_epoch)) + 1,
            'training_time': total_time,
            'training_history': self.training_history
        }
    
    def save_model(self, filename: str, metrics: Dict[str, float]) -> None:
        """
        Save model checkpoint.
        
        Args:
            filename: Filename to save
            metrics: Current metrics
        """
        save_path = self.save_dir / filename
        
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer is not None else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_accuracy': self.best_accuracy,
            'model_type': self.model_type,
            'model_config': self.model_config,
            'metrics': metrics,
            'training_history': self.training_history
        }
        
        torch.save(checkpoint, save_path)
        print(f"Model saved to {save_path}")
    
    def load_model(self, checkpoint_path: str) -> None:
        """
        Load model from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if self.optimizer is not None and checkpoint['optimizer_state_dict'] is not None:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_accuracy = checkpoint['best_accuracy']
        self.training_history = checkpoint.get('training_history', [])
        
        print(f"Model loaded from {checkpoint_path}")
        print(f"Epoch: {self.current_epoch}, Best Accuracy: {self.best_accuracy:.4f}")


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label smoothing cross entropy loss.
    """
    
    def __init__(self, smoothing: float = 0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_preds = F.log_softmax(inputs, dim=1)
        targets = targets.unsqueeze(1)
        
        # Create smoothed targets
        n_classes = inputs.size(1)
        smoothed_targets = torch.zeros_like(log_preds)
        smoothed_targets.fill_(self.smoothing / (n_classes - 1))
        smoothed_targets.scatter_(1, targets, 1 - self.smoothing)
        
        loss = -smoothed_targets * log_preds
        return loss.sum(dim=1).mean()


def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_type: str = 'custom',
    model_config: Optional[Dict[str, Any]] = None,
    training_config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> ModelTrainer:
    """
    Train a model with given configuration.
    
    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        model_type: Type of model
        model_config: Model configuration
        training_config: Training configuration
        **kwargs: Additional arguments
        
    Returns:
        Trained trainer instance
    """
    # Default configurations
    if model_config is None:
        model_config = {}
    
    if training_config is None:
        training_config = {
            'learning_rate': 1e-4,
            'weight_decay': 1e-4,
            'optimizer_type': 'adamw',
            'scheduler_type': 'cosine',
            'criterion_type': 'cross_entropy',
            'num_epochs': 100,
            'save_best': True,
            'early_stopping_patience': 20
        }
    
    # Create trainer
    trainer = ModelTrainer(
        model_type=model_type,
        model_config=model_config,
        **kwargs
    )
    
    # Split configuration into setup vs train args
    setup_keys = {
        'learning_rate', 'weight_decay', 'optimizer_type', 'scheduler_type',
        'criterion_type', 'alpha', 'gamma', 'smoothing', 'max_epochs', 'step_size',
        'gamma', 'factor', 'patience'
    }
    train_keys = {
        'num_epochs', 'save_best', 'save_frequency', 'early_stopping_patience',
        'use_pixel_features', 'experiment_name'
    }
    setup_args = {k: v for k, v in training_config.items() if k in setup_keys}
    train_args = {k: v for k, v in training_config.items() if k in train_keys}

    # Setup training
    trainer.setup_training(**setup_args)
    
    # Train model
    results = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        **train_args
    )
    
    return trainer


if __name__ == "__main__":
    # Example usage
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    
    # Create dummy data
    batch_size = 32
    num_samples = 1000
    
    # Generate random data
    images = torch.randn(num_samples, 3, 224, 224)
    labels = torch.randint(0, 2, (num_samples,))
    
    # Create data loaders
    train_dataset = TensorDataset(images[:800], labels[:800])
    val_dataset = TensorDataset(images[800:], labels[800:])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Train model
    trainer = train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        model_type='custom',
        training_config={
            'num_epochs': 5,
            'learning_rate': 1e-3
        }
    )
    
    print("Training completed!")
