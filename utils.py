import torch
import numpy as np
import random
import os
import json
import pickle
from typing import Dict, List, Any, Optional
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

def set_random_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device() -> torch.device:
    """Get the best available device"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device

def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count model parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }

def format_number(num: int) -> str:
    """Format large numbers with commas"""
    return f"{num:,}"

def calculate_model_size(model: torch.nn.Module) -> Dict[str, float]:
    """Calculate model size in different units"""
    param_count = sum(p.numel() for p in model.parameters())
    
    # Assuming float32 (4 bytes per parameter)
    size_bytes = param_count * 4
    size_kb = size_bytes / 1024
    size_mb = size_kb / 1024
    size_gb = size_mb / 1024
    
    return {
        'bytes': size_bytes,
        'kb': size_kb,
        'mb': size_mb,
        'gb': size_gb,
        'parameters': param_count
    }

def save_model_info(model: torch.nn.Module, filepath: str):
    """Save model information to JSON"""
    param_info = count_parameters(model)
    size_info = calculate_model_size(model)
    
    model_info = {
        'architecture': str(model),
        'parameters': param_info,
        'size': size_info,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(model_info, f, indent=2, ensure_ascii=False)

def create_directories(paths: List[str]):
    """Create directories if they don't exist"""
    for path in paths:
        os.makedirs(path, exist_ok=True)

def save_training_config(config: Dict, filepath: str):
    """Save training configuration"""
    config['timestamp'] = datetime.now().isoformat()
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

def load_training_config(filepath: str) -> Dict:
    """Load training configuration"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def format_time(seconds: float) -> str:
    """Format time in human readable format"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"

def calculate_perplexity(loss: float) -> float:
    """Calculate perplexity from loss"""
    return np.exp(loss) if loss < 100 else float('inf')

def plot_training_curves(training_history: Dict, save_path: Optional[str] = None):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss plot
    if 'losses' in training_history and training_history['losses']:
        axes[0, 0].plot(training_history['losses'])
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True)
    
    # Learning rate plot
    if 'learning_rates' in training_history and training_history['learning_rates']:
        axes[0, 1].plot(training_history['learning_rates'])
        axes[0, 1].set_title('Learning Rate')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Learning Rate')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(True)
    
    # Perplexity plot
    if 'perplexity' in training_history and training_history['perplexity']:
        perplexity = [p if p != float('inf') else None for p in training_history['perplexity']]
        axes[1, 0].plot(perplexity)
        axes[1, 0].set_title('Perplexity')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Perplexity')
        axes[1, 0].grid(True)
    
    # Training time plot
    if 'epoch_times' in training_history and training_history['epoch_times']:
        axes[1, 1].plot(training_history['epoch_times'])
        axes[1, 1].set_title('Epoch Training Time')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Time (seconds)')
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig

def create_progress_bar(current: int, total: int, width: int = 50) -> str:
    """Create a text progress bar"""
    progress = current / total
    filled = int(width * progress)
    bar = "█" * filled + "░" * (width - filled)
    percentage = progress * 100
    
    return f"[{bar}] {percentage:.1f}% ({current}/{total})"

class Timer:
    """Simple timer context manager"""
    
    def __init__(self, description: str = "Operation"):
        self.description = description
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        if self.start_time is not None:
            elapsed = self.end_time - self.start_time
            print(f"{self.description} completed in {format_time(elapsed)}")
    
    @property
    def elapsed(self) -> float:
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return 0.0

def validate_russian_text(text: str) -> bool:
    """Validate if text contains Russian characters"""
    russian_chars = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ'
    
    if not text or not text.strip():
        return False
    
    russian_char_count = sum(1 for char in text if char in russian_chars)
    total_alpha_chars = sum(1 for char in text if char.isalpha())
    
    if total_alpha_chars == 0:
        return False
    
    # At least 50% of alphabetic characters should be Russian
    return (russian_char_count / total_alpha_chars) >= 0.5

def clean_text_for_display(text: str, max_length: int = 100) -> str:
    """Clean text for display purposes"""
    if not text:
        return ""
    
    # Remove extra whitespaces
    text = ' '.join(text.split())
    
    # Truncate if too long
    if len(text) > max_length:
        text = text[:max_length] + "..."
    
    return text

def log_message(message: str, level: str = "INFO"):
    """Log message with timestamp"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {level}: {message}")

def save_object(obj: Any, filepath: str):
    """Save object using pickle"""
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)

def load_object(filepath: str) -> Any:
    """Load object using pickle"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def get_memory_usage() -> Dict[str, float]:
    """Get current memory usage"""
    import psutil
    
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    
    return {
        'rss_mb': memory_info.rss / 1024 / 1024,  # Resident Set Size
        'vms_mb': memory_info.vms / 1024 / 1024,  # Virtual Memory Size
        'percent': process.memory_percent()
    }

def print_system_info():
    """Print system information"""
    import platform
    import psutil
    
    print("=== System Information ===")
    print(f"Platform: {platform.system()} {platform.release()}")
    print(f"Python: {platform.python_version()}")
    print(f"CPU Cores: {psutil.cpu_count()}")
    print(f"RAM: {psutil.virtual_memory().total / 1024**3:.1f} GB")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    else:
        print("GPU: Not available")
    
    print("=" * 30)

def create_model_summary_table(model: torch.nn.Module) -> str:
    """Create a formatted model summary table"""
    param_info = count_parameters(model)
    size_info = calculate_model_size(model)
    
    summary = f"""
╔══════════════════════════════════════╗
║            Model Summary             ║
╠══════════════════════════════════════╣
║ Total Parameters: {param_info['total']:>15,} ║
║ Trainable Params: {param_info['trainable']:>15,} ║
║ Non-trainable:    {param_info['non_trainable']:>15,} ║
║                                      ║
║ Model Size:       {size_info['mb']:>12.1f} MB ║
║ Parameters:       {size_info['parameters']:>15,} ║
╚══════════════════════════════════════╝
"""
    
    return summary

def generate_model_report(model: torch.nn.Module, training_history: Optional[Dict] = None) -> str:
    """Generate a comprehensive model report"""
    report = []
    report.append("=" * 60)
    report.append("                 MODEL REPORT")
    report.append("=" * 60)
    
    # Model architecture
    report.append("\n1. MODEL ARCHITECTURE")
    report.append("-" * 30)
    report.append(create_model_summary_table(model))
    
    # Training history (if available)
    if training_history and training_history.get('losses'):
        report.append("\n2. TRAINING STATISTICS")
        report.append("-" * 30)
        
        losses = training_history['losses']
        report.append(f"Training Epochs: {len(losses)}")
        report.append(f"Final Loss: {losses[-1]:.4f}")
        report.append(f"Best Loss: {min(losses):.4f}")
        
        if 'perplexity' in training_history:
            perplexities = [p for p in training_history['perplexity'] if p != float('inf')]
            if perplexities:
                report.append(f"Final Perplexity: {perplexities[-1]:.2f}")
                report.append(f"Best Perplexity: {min(perplexities):.2f}")
        
        if 'epoch_times' in training_history:
            times = training_history['epoch_times']
            avg_time = sum(times) / len(times)
            report.append(f"Avg Epoch Time: {format_time(avg_time)}")
            report.append(f"Total Training Time: {format_time(sum(times))}")
    
    # System information
    report.append("\n3. SYSTEM INFORMATION")
    report.append("-" * 30)
    report.append(f"Device: {get_device()}")
    report.append(f"PyTorch Version: {torch.__version__}")
    
    memory_info = get_memory_usage()
    report.append(f"Memory Usage: {memory_info['rss_mb']:.1f} MB")
    
    report.append("\n" + "=" * 60)
    
    return "\n".join(report)

# Error handling utilities
class ModelError(Exception):
    """Custom exception for model-related errors"""
    pass

class TrainingError(Exception):
    """Custom exception for training-related errors"""
    pass

class DataError(Exception):
    """Custom exception for data-related errors"""
    pass

def handle_error(func):
    """Decorator for error handling"""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            log_message(f"Error in {func.__name__}: {str(e)}", "ERROR")
            raise
    return wrapper
