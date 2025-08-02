import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from typing import List, Dict, Tuple, Optional
import random
import time
from collections import defaultdict
import matplotlib.pyplot as plt

class DialogueDataset(Dataset):
    """Dataset class for dialogue training data"""
    
    def __init__(self, training_data: List[Dict]):
        self.data = training_data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'input_ids': torch.tensor(item['input_ids'], dtype=torch.long),
            'target_ids': torch.tensor(item['target_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(item['attention_mask'], dtype=torch.float)
        }


class ModelTrainer:
    """
    Trainer for Russian dialogue neural network
    """
    
    def __init__(self, model, vocabulary, text_processor, learning_rate=0.001):
        self.model = model
        self.vocabulary = vocabulary
        self.text_processor = text_processor
        self.learning_rate = learning_rate
        
        # Training components
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=0.01
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=3
        )
        
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding tokens
        
        # Training history
        self.training_history = {
            'losses': [],
            'learning_rates': [],
            'epoch_times': [],
            'perplexity': []
        }
        
        # Device selection
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        print(f"Training on device: {self.device}")
    
    def prepare_training_data(self, dialogues: List[Tuple[str, str]], 
                            max_length: int = 256) -> List[Dict]:
        """
        Prepare dialogue data for training
        
        Args:
            dialogues: List of (input, response) pairs
            max_length: Maximum sequence length
            
        Returns:
            Prepared training data
        """
        training_data = []
        
        for input_text, response_text in dialogues:
            # Skip empty dialogues
            if not input_text.strip() or not response_text.strip():
                continue
            
            try:
                # Create training sequences
                sequences = self.text_processor.create_training_sequences(
                    [(input_text, response_text)], max_length
                )
                training_data.extend(sequences)
                
            except Exception as e:
                print(f"Error processing dialogue: {e}")
                continue
        
        return training_data
    
    def train_epoch(self, dialogues: List[Tuple[str, str]], batch_size: int = 32) -> float:
        """
        Train for one epoch
        
        Args:
            dialogues: Training dialogues
            batch_size: Batch size for training
            
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        
        # Prepare training data
        training_data = self.prepare_training_data(dialogues)
        
        if not training_data:
            raise ValueError("No valid training data prepared")
        
        # Create dataset and dataloader
        dataset = DialogueDataset(training_data)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        total_loss = 0.0
        num_batches = 0
        
        for batch in dataloader:
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            target_ids = batch['target_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(input_ids, attention_mask)
            
            # Calculate loss
            # Reshape for loss calculation
            loss = self.criterion(
                outputs.view(-1, outputs.size(-1)),
                target_ids.view(-1)
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else float('inf')
        
        # Update learning rate scheduler
        self.scheduler.step(avg_loss)
        
        # Record training statistics
        current_lr = self.optimizer.param_groups[0]['lr']
        perplexity = np.exp(avg_loss) if avg_loss < 10 else float('inf')
        
        self.training_history['losses'].append(avg_loss)
        self.training_history['learning_rates'].append(current_lr)
        self.training_history['perplexity'].append(perplexity)
        
        return avg_loss
    
    def train_multiple_epochs(self, dialogues: List[Tuple[str, str]], 
                            num_epochs: int = 12, batch_size: int = 32,
                            validation_split: float = 0.1) -> Dict:
        """
        Train model for multiple epochs
        
        Args:
            dialogues: Training dialogues
            num_epochs: Number of epochs to train
            batch_size: Batch size
            validation_split: Fraction of data to use for validation
            
        Returns:
            Training results dictionary
        """
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Total dialogues: {len(dialogues)}")
        
        # Split data into train/validation
        random.shuffle(dialogues)
        val_size = int(len(dialogues) * validation_split)
        val_dialogues = dialogues[:val_size] if val_size > 0 else []
        train_dialogues = dialogues[val_size:]
        
        print(f"Training dialogues: {len(train_dialogues)}")
        print(f"Validation dialogues: {len(val_dialogues)}")
        
        best_val_loss = float('inf')
        best_epoch = 0
        patience_counter = 0
        max_patience = 5
        
        epoch_results = []
        
        for epoch in range(num_epochs):
            start_time = time.time()
            
            # Training
            train_loss = self.train_epoch(train_dialogues, batch_size)
            
            # Validation
            val_loss = 0.0
            if val_dialogues:
                val_loss = self.evaluate(val_dialogues, batch_size)
            
            epoch_time = time.time() - start_time
            self.training_history['epoch_times'].append(epoch_time)
            
            # Calculate perplexity
            train_perplexity = np.exp(train_loss) if train_loss < 10 else float('inf')
            val_perplexity = np.exp(val_loss) if val_loss < 10 else float('inf')
            
            epoch_result = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_perplexity': train_perplexity,
                'val_perplexity': val_perplexity,
                'epoch_time': epoch_time,
                'learning_rate': self.optimizer.param_groups[0]['lr']
            }
            
            epoch_results.append(epoch_result)
            
            print(f"Epoch {epoch + 1}/{num_epochs}:")
            print(f"  Train Loss: {train_loss:.4f}, Train Perplexity: {train_perplexity:.2f}")
            if val_dialogues:
                print(f"  Val Loss: {val_loss:.4f}, Val Perplexity: {val_perplexity:.2f}")
            print(f"  Time: {epoch_time:.2f}s, LR: {epoch_result['learning_rate']:.6f}")
            
            # Early stopping based on validation loss
            if val_dialogues and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                patience_counter = 0
                
                # Save best model
                self.save_checkpoint('best_model.pt', epoch + 1, val_loss)
            else:
                patience_counter += 1
            
            if patience_counter >= max_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break
        
        training_results = {
            'epoch_results': epoch_results,
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'total_epochs': epoch + 1,
            'final_train_loss': train_loss,
            'training_history': self.training_history
        }
        
        print(f"Training completed!")
        print(f"Best validation loss: {best_val_loss:.4f} at epoch {best_epoch}")
        
        return training_results
    
    def evaluate(self, dialogues: List[Tuple[str, str]], batch_size: int = 32) -> float:
        """
        Evaluate model on validation data
        
        Args:
            dialogues: Validation dialogues
            batch_size: Batch size for evaluation
            
        Returns:
            Average validation loss
        """
        self.model.eval()
        
        # Prepare validation data
        val_data = self.prepare_training_data(dialogues)
        
        if not val_data:
            return float('inf')
        
        dataset = DialogueDataset(val_data)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                target_ids = batch['target_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                
                loss = self.criterion(
                    outputs.view(-1, outputs.size(-1)),
                    target_ids.view(-1)
                )
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else float('inf')
    
    def generate_response(self, input_text: str, max_length: int = 50, 
                         temperature: float = 1.0, do_sample: bool = True) -> str:
        """
        Generate response for input text
        
        Args:
            input_text: Input text
            max_length: Maximum generation length
            temperature: Sampling temperature
            do_sample: Whether to use sampling
            
        Returns:
            Generated response
        """
        self.model.eval()
        
        # Preprocess input
        processed = self.text_processor.preprocess_for_inference(input_text)
        input_ids = processed['input_ids'].to(self.device)
        
        with torch.no_grad():
            generated = self.model.generate(
                input_ids,
                max_length=max_length,
                temperature=temperature,
                do_sample=do_sample
            )
        
        # Decode response
        generated_tokens = generated[0].cpu().numpy().tolist()
        response = self.text_processor.detokenize(generated_tokens)
        
        return response
    
    def save_checkpoint(self, filepath: str, epoch: int, loss: float):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss': loss,
            'training_history': self.training_history,
            'vocabulary': self.vocabulary,
            'text_processor': self.text_processor
        }
        
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load training checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.training_history = checkpoint['training_history']
        
        return checkpoint['epoch'], checkpoint['loss']
    
    def plot_training_history(self):
        """Plot training history"""
        if not self.training_history['losses']:
            print("No training history to plot")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss plot
        ax1.plot(self.training_history['losses'])
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.grid(True)
        
        # Learning rate plot
        ax2.plot(self.training_history['learning_rates'])
        ax2.set_title('Learning Rate')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Learning Rate')
        ax2.set_yscale('log')
        ax2.grid(True)
        
        # Perplexity plot
        if self.training_history['perplexity']:
            perplexity = [p if p != float('inf') else None for p in self.training_history['perplexity']]
            ax3.plot(perplexity)
            ax3.set_title('Perplexity')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Perplexity')
            ax3.grid(True)
        
        # Training time plot
        if self.training_history['epoch_times']:
            ax4.plot(self.training_history['epoch_times'])
            ax4.set_title('Epoch Training Time')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Time (seconds)')
            ax4.grid(True)
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def get_model_summary(self) -> Dict:
        """Get model summary statistics"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        summary = {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': total_params - trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024),  # Assuming float32
            'vocabulary_size': len(self.vocabulary.word_to_idx),
            'device': str(self.device),
            'current_learning_rate': self.optimizer.param_groups[0]['lr']
        }
        
        return summary
