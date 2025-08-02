import re
import string
import unicodedata
from typing import List, Dict, Tuple
import torch

class RussianTextProcessor:
    """
    Text processor for Russian language with tokenization and preprocessing
    """
    
    def __init__(self, vocabulary=None):
        self.vocabulary = vocabulary
        
        # Russian-specific patterns
        self.russian_letters = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ'
        self.punctuation = '.,!?;:()[]{}"\'-—–…«»„"''""№%@#$^&*+=<>/\\|~`'
        
        # Regex patterns
        self.word_pattern = re.compile(r'[а-яё]+|[А-ЯЁ][а-яё]*|[0-9]+|[.,!?;:()\[\]{}"\'\-—–…«»„"''""№%@#$^&*+=<>/\\|~`]')
        self.sentence_pattern = re.compile(r'[.!?]+')
        self.whitespace_pattern = re.compile(r'\s+')
        
        # Common Russian contractions and abbreviations
        self.contractions = {
            'т.д.': 'так далее',
            'т.п.': 'тому подобное',
            'и т.д.': 'и так далее',
            'и т.п.': 'и тому подобное',
            'др.': 'другие',
            'г.': 'год',
            'р.': 'рубль',
            'руб.': 'рублей',
            'коп.': 'копеек',
            'см.': 'смотри',
            'стр.': 'страница',
        }
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize Russian text
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Normalize unicode characters
        text = unicodedata.normalize('NFKC', text)
        
        # Replace multiple whitespaces with single space
        text = self.whitespace_pattern.sub(' ', text)
        
        # Expand contractions
        for contraction, expansion in self.contractions.items():
            text = text.replace(contraction, expansion)
        
        # Remove extra spaces around punctuation
        text = re.sub(r'\s+([.,:;!?])', r'\1', text)
        text = re.sub(r'([.,:;!?])\s+', r'\1 ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def tokenize(self, text: str) -> List[int]:
        """
        Tokenize Russian text into token IDs
        
        Args:
            text: Input text
            
        Returns:
            List of token IDs
        """
        if not self.vocabulary:
            raise ValueError("Vocabulary not provided")
        
        # Clean text
        text = self.clean_text(text)
        
        # Find all tokens using regex
        tokens = self.word_pattern.findall(text.lower())
        
        # Convert to IDs
        token_ids = []
        for token in tokens:
            if token in self.vocabulary.word_to_idx:
                token_ids.append(self.vocabulary.word_to_idx[token])
            else:
                # Use UNK token for unknown words
                token_ids.append(self.vocabulary.word_to_idx.get('<UNK>', 1))
        
        return token_ids
    
    def detokenize(self, token_ids: List[int]) -> str:
        """
        Convert token IDs back to text
        
        Args:
            token_ids: List of token IDs
            
        Returns:
            Reconstructed text
        """
        if not self.vocabulary:
            raise ValueError("Vocabulary not provided")
        
        tokens = []
        for token_id in token_ids:
            if token_id in self.vocabulary.idx_to_word:
                token = self.vocabulary.idx_to_word[token_id]
                # Skip special tokens
                if token not in ['<PAD>', '<SOS>', '<EOS>', '<UNK>']:
                    tokens.append(token)
        
        # Reconstruct text with proper spacing
        text = ""
        for i, token in enumerate(tokens):
            if i == 0:
                text = token
            elif token in self.punctuation:
                text += token
            elif tokens[i-1] in self.punctuation and token.isalpha():
                text += " " + token.capitalize() if tokens[i-1] in '.!?' else " " + token
            else:
                text += " " + token
        
        return text.strip()
    
    def sentence_split(self, text: str) -> List[str]:
        """
        Split text into sentences
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        text = self.clean_text(text)
        
        # Split by sentence endings
        sentences = self.sentence_pattern.split(text)
        
        # Clean and filter sentences
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and len(sentence) > 3:  # Filter very short sentences
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences
    
    def extract_dialogue_pairs(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract dialogue pairs from text
        
        Args:
            text: Input dialogue text
            
        Returns:
            List of (input, response) pairs
        """
        lines = text.strip().split('\n')
        dialogue_pairs = []
        
        current_input = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Simple dialogue format: alternating lines
            if current_input is None:
                current_input = line
            else:
                dialogue_pairs.append((current_input, line))
                current_input = None
        
        return dialogue_pairs
    
    def create_training_sequences(self, dialogue_pairs: List[Tuple[str, str]], 
                                max_length: int = 512) -> List[Dict]:
        """
        Create training sequences from dialogue pairs
        
        Args:
            dialogue_pairs: List of (input, response) pairs
            max_length: Maximum sequence length
            
        Returns:
            List of training examples
        """
        training_data = []
        
        for input_text, response_text in dialogue_pairs:
            # Tokenize input and response
            input_tokens = self.tokenize(input_text)
            response_tokens = self.tokenize(response_text)
            
            # Add special tokens
            sos_token = self.vocabulary.word_to_idx.get('<SOS>', 1)
            eos_token = self.vocabulary.word_to_idx.get('<EOS>', 2)
            
            # Create input sequence: <SOS> + input + response + <EOS>
            full_sequence = [sos_token] + input_tokens + response_tokens + [eos_token]
            
            # Truncate if too long
            if len(full_sequence) > max_length:
                full_sequence = full_sequence[:max_length]
                full_sequence[-1] = eos_token  # Ensure EOS at the end
            
            # Create input and target sequences
            input_seq = full_sequence[:-1]  # All except last token
            target_seq = full_sequence[1:]  # All except first token
            
            # Pad sequences if needed
            pad_token = self.vocabulary.word_to_idx.get('<PAD>', 0)
            
            while len(input_seq) < max_length - 1:
                input_seq.append(pad_token)
            while len(target_seq) < max_length - 1:
                target_seq.append(pad_token)
            
            # Create attention mask
            attention_mask = [1 if token != pad_token else 0 for token in input_seq]
            
            training_data.append({
                'input_ids': input_seq,
                'target_ids': target_seq,
                'attention_mask': attention_mask,
                'original_input': input_text,
                'original_response': response_text
            })
        
        return training_data
    
    def preprocess_for_inference(self, text: str, max_length: int = 256) -> Dict:
        """
        Preprocess text for model inference
        
        Args:
            text: Input text
            max_length: Maximum sequence length
            
        Returns:
            Preprocessed data dictionary
        """
        # Tokenize input
        tokens = self.tokenize(text)
        
        # Add SOS token
        sos_token = self.vocabulary.word_to_idx.get('<SOS>', 1)
        input_tokens = [sos_token] + tokens
        
        # Truncate if too long
        if len(input_tokens) > max_length:
            input_tokens = input_tokens[:max_length]
        
        # Create attention mask
        attention_mask = [1] * len(input_tokens)
        
        # Pad if needed
        pad_token = self.vocabulary.word_to_idx.get('<PAD>', 0)
        while len(input_tokens) < max_length:
            input_tokens.append(pad_token)
            attention_mask.append(0)
        
        return {
            'input_ids': torch.tensor(input_tokens).unsqueeze(0),
            'attention_mask': torch.tensor(attention_mask).unsqueeze(0),
            'original_text': text
        }
    
    def is_russian_text(self, text: str) -> bool:
        """
        Check if text contains Russian characters
        
        Args:
            text: Input text
            
        Returns:
            True if text contains Russian characters
        """
        russian_char_count = sum(1 for char in text if char in self.russian_letters)
        total_alpha_chars = sum(1 for char in text if char.isalpha())
        
        if total_alpha_chars == 0:
            return False
        
        return (russian_char_count / total_alpha_chars) > 0.5
    
    def get_text_statistics(self, text: str) -> Dict:
        """
        Get statistics about the text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with text statistics
        """
        sentences = self.sentence_split(text)
        tokens = self.tokenize(text) if self.vocabulary else self.word_pattern.findall(text.lower())
        
        words = [token for token in self.word_pattern.findall(text.lower()) 
                if re.match(r'[а-яё]+', token)]
        
        stats = {
            'character_count': len(text),
            'word_count': len(words),
            'sentence_count': len(sentences),
            'token_count': len(tokens),
            'avg_sentence_length': sum(len(s.split()) for s in sentences) / len(sentences) if sentences else 0,
            'is_russian': self.is_russian_text(text),
            'russian_char_percentage': sum(1 for char in text if char in self.russian_letters) / len(text) * 100 if text else 0
        }
        
        return stats
