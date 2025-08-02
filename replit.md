# Overview

This is a Russian dialogue processing neural network system built with Streamlit and PyTorch. The application implements a 6-layer neural architecture specifically designed for understanding and generating Russian language dialogues. The system includes comprehensive text processing capabilities for the Russian language, vocabulary management, model training infrastructure, and an interactive web interface for experimentation and analysis.

# User Preferences

Preferred communication style: Simple, everyday language.

## Recent Changes (August 2, 2025)
- ✅ Upgraded to 2-layer LSTM architecture with attention mechanism for better Russian dialogue understanding
- ✅ Created ExtendedRussianVocabulary with 7000+ words including full Russian morphology
- ✅ Fixed inplace operation errors that prevented gradient computation during training
- ✅ Added comprehensive Russian language features: prefixes, suffixes, punctuation, pronouns, verbs, adjectives, adverbs, numerals
- ✅ Integrated automatic training data generation (8000 Russian dialogue examples)
- 🔄 Currently resolving LSP diagnostics for text processor and vocabulary integration

# System Architecture

## Frontend Architecture
- **Streamlit Web Interface**: Multi-page application with navigation sidebar
- **Interactive Components**: Model training controls, text input/output, visualization dashboards
- **Session State Management**: Persistent storage of model, vocabulary, and training history across user sessions
- **Visualization**: Matplotlib and Plotly integration for training metrics and analysis charts

## Backend Architecture
- **6-Layer Neural Network**: Custom PyTorch implementation with embedding, LSTM, and fully connected layers
- **Modular Design**: Separated concerns across specialized classes for text processing, vocabulary management, training, and data handling
- **Russian Language Processing**: Specialized text processor with Russian-specific tokenization, cleaning, and normalization
- **Vocabulary Management**: Frequency-based vocabulary builder with special tokens and Russian language patterns

## Core Components
1. **RussianDialogueNet**: Main neural network class with positional encoding and layer normalization
2. **RussianTextProcessor**: Handles Russian text cleaning, tokenization, and preprocessing
3. **RussianVocabulary**: Manages word-to-index mappings with Russian language support
4. **ModelTrainer**: Training pipeline with optimization, scheduling, and dataset management
5. **DialogueDataHandler**: Data loading and preprocessing for dialogue training

## Data Architecture
- **Token-based Processing**: Text converted to numerical sequences for neural network input
- **Sequence Modeling**: LSTM layers for temporal dependencies in dialogue structure
- **Attention Mechanisms**: Positional encoding for better sequence understanding
- **Training Data Format**: Structured input/target pairs with attention masks

## Training Infrastructure
- **AdamW Optimizer**: Advanced optimization with weight decay
- **Learning Rate Scheduling**: Adaptive learning rate adjustment during training
- **Regularization**: Dropout layers and layer normalization for model stability
- **Device Management**: Automatic GPU/CPU detection and utilization

# External Dependencies

## Core ML Framework
- **PyTorch**: Primary deep learning framework for neural network implementation
- **NumPy**: Numerical computations and array operations

## Web Framework
- **Streamlit**: Interactive web application framework for the user interface

## Data Processing
- **Pandas**: Data manipulation and analysis for training datasets
- **Pickle**: Model and vocabulary serialization for persistence

## Visualization
- **Matplotlib**: Static plotting for training metrics and analysis
- **Plotly**: Interactive charts and graphs for real-time visualization
- **Seaborn**: Statistical data visualization (imported in utils)

## Text Processing
- **Re (Regex)**: Pattern matching for Russian text processing
- **Unicodedata**: Unicode normalization for text cleaning
- **String**: Built-in string operations and constants

## System Utilities
- **OS**: File system operations for model saving/loading
- **Time/Datetime**: Timestamp management for training logs
- **Collections**: Specialized data structures (Counter, defaultdict)
- **Random**: Randomization for training reproducibility
- **Math**: Mathematical operations for neural network computations