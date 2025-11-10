"""
Comprehensive evaluation metrics for AI-generated image detection.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix,
    classification_report, average_precision_score
)
from typing import Dict, Any, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json


def calculate_metrics(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    y_prob: Optional[Union[List, np.ndarray]] = None,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Calculate comprehensive evaluation metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional)
        class_names: Names of classes
        
    Returns:
        Dictionary of calculated metrics
    """
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    if y_prob is not None:
        y_prob = np.array(y_prob)
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Per-class metrics
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Initialize results
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'precision_per_class': precision_per_class.tolist(),
        'recall_per_class': recall_per_class.tolist(),
        'f1_per_class': f1_per_class.tolist(),
        'confusion_matrix': cm.tolist()
    }
    
    # Add probability-based metrics if available
    if y_prob is not None:
        # Handle binary and multiclass cases
        if len(np.unique(y_true)) == 2:
            # Binary classification
            if y_prob.ndim == 2:
                y_prob_binary = y_prob[:, 1]  # Use positive class probability
            else:
                y_prob_binary = y_prob
            
            try:
                auc = roc_auc_score(y_true, y_prob_binary)
                ap = average_precision_score(y_true, y_prob_binary)
                metrics['auc'] = auc
                metrics['average_precision'] = ap
            except ValueError:
                metrics['auc'] = 0.0
                metrics['average_precision'] = 0.0
        else:
            # Multiclass classification
            try:
                auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='weighted')
                metrics['auc'] = auc
            except ValueError:
                metrics['auc'] = 0.0
    
    # Add class names if provided
    if class_names:
        metrics['class_names'] = class_names
        metrics['per_class_metrics'] = {}
        for i, class_name in enumerate(class_names):
            if i < len(precision_per_class):
                metrics['per_class_metrics'][class_name] = {
                    'precision': precision_per_class[i],
                    'recall': recall_per_class[i],
                    'f1_score': f1_per_class[i]
                }
    
    return metrics


def calculate_detailed_metrics(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    y_prob: Optional[Union[List, np.ndarray]] = None,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Calculate detailed evaluation metrics including ROC and PR curves.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities
        class_names: Names of classes
        
    Returns:
        Dictionary of detailed metrics
    """
    # Get basic metrics
    metrics = calculate_metrics(y_true, y_pred, y_prob, class_names)
    
    if y_prob is not None:
        y_prob = np.array(y_prob)
        y_true = np.array(y_true)
        
        # ROC curve
        if len(np.unique(y_true)) == 2:
            # Binary classification
            if y_prob.ndim == 2:
                y_prob_binary = y_prob[:, 1]
            else:
                y_prob_binary = y_prob
            
            fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob_binary)
            precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_true, y_prob_binary)
            
            metrics['roc_curve'] = {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'thresholds': roc_thresholds.tolist()
            }
            
            metrics['precision_recall_curve'] = {
                'precision': precision_curve.tolist(),
                'recall': recall_curve.tolist(),
                'thresholds': pr_thresholds.tolist()
            }
    
    return metrics


class MetricsTracker:
    """
    Track metrics during training and evaluation.
    """
    
    def __init__(self, class_names: Optional[List[str]] = None):
        """
        Initialize metrics tracker.
        
        Args:
            class_names: Names of classes
        """
        self.class_names = class_names or ['Class_0', 'Class_1']
        self.reset()
    
    def reset(self):
        """Reset all tracked metrics."""
        self.predictions = []
        self.labels = []
        self.probabilities = []
        self.losses = []
        self.epoch_metrics = []
    
    def update(
        self,
        predictions: Union[List, np.ndarray],
        labels: Union[List, np.ndarray],
        probabilities: Optional[Union[List, np.ndarray]] = None,
        loss: Optional[float] = None
    ):
        """
        Update tracker with new predictions.
        
        Args:
            predictions: Predicted labels
            labels: True labels
            probabilities: Predicted probabilities
            loss: Loss value
        """
        self.predictions.extend(predictions)
        self.labels.extend(labels)
        
        if probabilities is not None:
            self.probabilities.extend(probabilities)
        
        if loss is not None:
            self.losses.append(loss)
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current metrics from tracked data."""
        if not self.predictions:
            return {}
        
        y_prob = self.probabilities if self.probabilities else None
        return calculate_metrics(
            self.labels,
            self.predictions,
            y_prob,
            self.class_names
        )
    
    def get_epoch_summary(self) -> Dict[str, Any]:
        """Get summary of current epoch."""
        metrics = self.get_current_metrics()
        
        if self.losses:
            metrics['loss'] = np.mean(self.losses)
        
        return metrics
    
    def reset_epoch(self):
        """Reset epoch-specific data."""
        self.predictions = []
        self.labels = []
        self.probabilities = []
        self.losses = []
    
    def save_epoch_metrics(self, epoch: int):
        """Save metrics for current epoch."""
        epoch_metrics = self.get_epoch_summary()
        epoch_metrics['epoch'] = epoch
        self.epoch_metrics.append(epoch_metrics)
        self.reset_epoch()


def plot_confusion_matrix(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    title: str = 'Confusion Matrix'
) -> plt.Figure:
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names of classes
        save_path: Path to save plot
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(cm))]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )
    
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_roc_curve(
    y_true: Union[List, np.ndarray],
    y_prob: Union[List, np.ndarray],
    save_path: Optional[str] = None,
    title: str = 'ROC Curve'
) -> plt.Figure:
    """
    Plot ROC curve.
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        save_path: Path to save plot
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1]  # Use positive class probability
    
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_precision_recall_curve(
    y_true: Union[List, np.ndarray],
    y_prob: Union[List, np.ndarray],
    save_path: Optional[str] = None,
    title: str = 'Precision-Recall Curve'
) -> plt.Figure:
    """
    Plot precision-recall curve.
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        save_path: Path to save plot
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1]  # Use positive class probability
    
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, linewidth=2, label=f'PR Curve (AP = {ap:.3f})')
    
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_training_history(
    history: List[Dict[str, Any]],
    save_path: Optional[str] = None,
    title: str = 'Training History'
) -> plt.Figure:
    """
    Plot training history.
    
    Args:
        history: Training history
        save_path: Path to save plot
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    if not history:
        raise ValueError("Empty training history")
    
    epochs = [h['epoch'] for h in history]
    
    # Extract metrics
    train_loss = [h.get('train_metrics', {}).get('loss', 0) for h in history]
    val_loss = [h.get('val_metrics', {}).get('loss', 0) for h in history]
    train_acc = [h.get('train_metrics', {}).get('accuracy', 0) for h in history]
    val_acc = [h.get('val_metrics', {}).get('accuracy', 0) for h in history]
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss plot
    ax1.plot(epochs, train_loss, label='Train Loss', linewidth=2)
    ax1.plot(epochs, val_loss, label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, train_acc, label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, val_acc, label='Val Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # F1 Score plot
    train_f1 = [h.get('train_metrics', {}).get('f1_score', 0) for h in history]
    val_f1 = [h.get('val_metrics', {}).get('f1_score', 0) for h in history]
    ax3.plot(epochs, train_f1, label='Train F1', linewidth=2)
    ax3.plot(epochs, val_f1, label='Val F1', linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('F1 Score')
    ax3.set_title('Training and Validation F1 Score')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Learning rate plot
    lr = [h.get('learning_rate', 0) for h in history]
    ax4.plot(epochs, lr, label='Learning Rate', linewidth=2)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Learning Rate')
    ax4.set_title('Learning Rate Schedule')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def generate_evaluation_report(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    y_prob: Optional[Union[List, np.ndarray]] = None,
    class_names: Optional[List[str]] = None,
    save_dir: str = 'evaluation_results'
) -> Dict[str, Any]:
    """
    Generate comprehensive evaluation report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities
        class_names: Names of classes
        save_dir: Directory to save results
        
    Returns:
        Evaluation report
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Calculate metrics
    metrics = calculate_detailed_metrics(y_true, y_pred, y_prob, class_names)
    
    # Generate plots
    plots = {}
    
    # Confusion matrix
    cm_fig = plot_confusion_matrix(
        y_true, y_pred, class_names,
        save_path=str(save_path / 'confusion_matrix.png')
    )
    plots['confusion_matrix'] = str(save_path / 'confusion_matrix.png')
    
    # ROC curve (if probabilities available)
    if y_prob is not None:
        roc_fig = plot_roc_curve(
            y_true, y_prob,
            save_path=str(save_path / 'roc_curve.png')
        )
        plots['roc_curve'] = str(save_path / 'roc_curve.png')
        
        pr_fig = plot_precision_recall_curve(
            y_true, y_prob,
            save_path=str(save_path / 'precision_recall_curve.png')
        )
        plots['precision_recall_curve'] = str(save_path / 'precision_recall_curve.png')
    
    # Save metrics to JSON
    metrics_path = save_path / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Generate text report
    report_path = save_path / 'evaluation_report.txt'
    with open(report_path, 'w') as f:
        f.write("AI-Generated Image Detection - Evaluation Report\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Overall Metrics:\n")
        f.write(f"  Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"  Precision: {metrics['precision']:.4f}\n")
        f.write(f"  Recall: {metrics['recall']:.4f}\n")
        f.write(f"  F1-Score: {metrics['f1_score']:.4f}\n")
        
        if 'auc' in metrics:
            f.write(f"  AUC: {metrics['auc']:.4f}\n")
        
        if 'average_precision' in metrics:
            f.write(f"  Average Precision: {metrics['average_precision']:.4f}\n")
        
        f.write("\nPer-Class Metrics:\n")
        if 'per_class_metrics' in metrics:
            for class_name, class_metrics in metrics['per_class_metrics'].items():
                f.write(f"  {class_name}:\n")
                f.write(f"    Precision: {class_metrics['precision']:.4f}\n")
                f.write(f"    Recall: {class_metrics['recall']:.4f}\n")
                f.write(f"    F1-Score: {class_metrics['f1_score']:.4f}\n")
        
        f.write(f"\nConfusion Matrix:\n")
        cm = np.array(metrics['confusion_matrix'])
        for i, row in enumerate(cm):
            f.write(f"  {row}\n")
    
    # Create report summary
    report = {
        'metrics': metrics,
        'plots': plots,
        'metrics_path': str(metrics_path),
        'report_path': str(report_path),
        'save_directory': str(save_path)
    }
    
    print(f"Evaluation report generated in {save_path}")
    print(f"Metrics saved to {metrics_path}")
    print(f"Text report saved to {report_path}")
    
    return report


def compare_models(
    model_results: Dict[str, Dict[str, Any]],
    save_path: Optional[str] = None,
    title: str = 'Model Comparison'
) -> plt.Figure:
    """
    Compare multiple models' performance.
    
    Args:
        model_results: Dictionary of model results
        save_path: Path to save plot
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    model_names = list(model_results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
    
    # Extract metrics for each model
    model_metrics = {}
    for model_name in model_names:
        model_metrics[model_name] = []
        for metric in metrics:
            if metric in model_results[model_name]:
                model_metrics[model_name].append(model_results[model_name][metric])
            else:
                model_metrics[model_name].append(0.0)
    
    # Create comparison plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    x = np.arange(len(metrics))
    width = 0.8 / len(model_names)
    
    for i, (model_name, values) in enumerate(model_metrics.items()):
        ax.bar(x + i * width, values, width, label=model_name)
    
    ax.set_xlabel('Metrics')
    ax.set_ylabel('Score')
    ax.set_title(title)
    ax.set_xticks(x + width * (len(model_names) - 1) / 2)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (model_name, values) in enumerate(model_metrics.items()):
        for j, value in enumerate(values):
            ax.text(j + i * width, value + 0.01, f'{value:.3f}',
                   ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


if __name__ == "__main__":
    # Example usage
    import numpy as np
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    
    # True labels
    y_true = np.random.randint(0, 2, n_samples)
    
    # Predicted labels (with some noise)
    y_pred = y_true.copy()
    noise_indices = np.random.choice(n_samples, size=int(0.1 * n_samples), replace=False)
    y_pred[noise_indices] = 1 - y_pred[noise_indices]
    
    # Predicted probabilities
    y_prob = np.random.rand(n_samples, 2)
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred, y_prob, ['Real', 'AI-Generated'])
    
    print("Evaluation Metrics:")
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    # Generate evaluation report
    report = generate_evaluation_report(
        y_true, y_pred, y_prob,
        class_names=['Real', 'AI-Generated'],
        save_dir='test_evaluation'
    )
    
    print(f"\nEvaluation report generated in: {report['save_directory']}")
