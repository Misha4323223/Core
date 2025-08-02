import re
import pickle
from collections import Counter, defaultdict
from typing import List, Dict, Set, Tuple
import unicodedata

class RussianVocabulary:
    """
    Russian vocabulary builder and manager for neural network training
    """
    
    def __init__(self, vocab_size: int = 5000, min_freq: int = 2):
        self.vocab_size = vocab_size
        self.min_freq = min_freq
        
        # Core dictionaries
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.word_freq = Counter()
        
        # Special tokens
        self.special_tokens = {
            '<PAD>': 0,  # Padding token
            '<UNK>': 1,  # Unknown token
            '<SOS>': 2,  # Start of sequence
            '<EOS>': 3,  # End of sequence
        }
        
        # Initialize with special tokens
        self._initialize_special_tokens()
        
        # Russian language specific patterns
        self.russian_alphabet = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ'
        self.punctuation = '.,!?;:()[]{}"\'-—–…«»„"''""№%@#$^&*+=<>/\\|~`'
        self.digits = '0123456789'
        
        # Common Russian words and patterns
        self.common_russian_words = self._get_common_russian_words()
        self.russian_suffixes = self._get_russian_suffixes()
        self.russian_prefixes = self._get_russian_prefixes()
    
    def _initialize_special_tokens(self):
        """Initialize special tokens in vocabulary"""
        for token, idx in self.special_tokens.items():
            self.word_to_idx[token] = idx
            self.idx_to_word[idx] = token
    
    def _get_common_russian_words(self) -> List[str]:
        """Get list of most common Russian words"""
        return [
            # Pronouns
            'я', 'ты', 'он', 'она', 'оно', 'мы', 'вы', 'они',
            'мой', 'твой', 'его', 'её', 'наш', 'ваш', 'их',
            'этот', 'тот', 'такой', 'который', 'что', 'кто',
            
            # Prepositions
            'в', 'на', 'с', 'по', 'за', 'к', 'от', 'до', 'для',
            'из', 'у', 'о', 'об', 'при', 'над', 'под', 'через',
            
            # Conjunctions
            'и', 'а', 'но', 'или', 'что', 'как', 'когда', 'где',
            'если', 'чтобы', 'потому', 'поэтому', 'так', 'ведь',
            
            # Common verbs
            'быть', 'есть', 'иметь', 'делать', 'говорить', 'знать',
            'думать', 'видеть', 'слышать', 'идти', 'ехать', 'жить',
            'работать', 'учиться', 'любить', 'хотеть', 'мочь',
            
            # Common nouns
            'человек', 'время', 'день', 'год', 'жизнь', 'дом', 'семья',
            'работа', 'дело', 'место', 'страна', 'город', 'мир',
            'слово', 'вопрос', 'ответ', 'друг', 'рука', 'голова',
            
            # Common adjectives
            'большой', 'маленький', 'хороший', 'плохой', 'новый', 'старый',
            'красивый', 'умный', 'важный', 'интересный', 'трудный',
            
            # Numbers
            'один', 'два', 'три', 'четыре', 'пять', 'шесть', 'семь',
            'восемь', 'девять', 'десять', 'много', 'мало', 'всё', 'все',
            
            # Common adverbs
            'очень', 'хорошо', 'плохо', 'быстро', 'медленно', 'сейчас',
            'всегда', 'никогда', 'иногда', 'уже', 'ещё', 'только',
            'тоже', 'также', 'здесь', 'там', 'везде', 'нигде',
            
            # Particles and interjections
            'не', 'ни', 'да', 'нет', 'ну', 'ах', 'ох', 'эх', 'ой',
            'привет', 'пока', 'спасибо', 'пожалуйста', 'извините',
        ]
    
    def _get_russian_suffixes(self) -> List[str]:
        """Get common Russian suffixes"""
        return [
            # Noun suffixes
            'ость', 'ение', 'ание', 'ость', 'изм', 'ация', 'ция',
            'ник', 'щик', 'тель', 'арь', 'ист', 'ант', 'ент',
            
            # Adjective suffixes
            'ный', 'ская', 'ское', 'ные', 'ский', 'цкий', 'ний',
            'овый', 'евый', 'ивый', 'ливый', 'чивый', 'атый',
            
            # Verb suffixes
            'ать', 'ять', 'еть', 'ить', 'ови', 'ева', 'ыва', 'ива',
            
            # Adverb suffixes
            'но', 'ски', 'цки', 'ьи'
        ]
    
    def _get_russian_prefixes(self) -> List[str]:
        """Get common Russian prefixes"""
        return [
            'без', 'бес', 'в', 'во', 'воз', 'вос', 'вз', 'взо',
            'до', 'за', 'из', 'изо', 'ис', 'на', 'над', 'надо',
            'не', 'недо', 'о', 'об', 'обо', 'от', 'ото', 'пере',
            'по', 'под', 'подо', 'пре', 'пред', 'предо', 'при',
            'про', 'раз', 'разо', 'рас', 'с', 'со', 'у'
        ]
    
    def create_default_vocabulary(self):
        """Create a default Russian vocabulary"""
        # Add common Russian words
        current_idx = len(self.special_tokens)
        
        for word in self.common_russian_words:
            if word not in self.word_to_idx:
                self.word_to_idx[word] = current_idx
                self.idx_to_word[current_idx] = word
                current_idx += 1
        
        # Add punctuation
        for punct in self.punctuation:
            if punct not in self.word_to_idx:
                self.word_to_idx[punct] = current_idx
                self.idx_to_word[current_idx] = punct
                current_idx += 1
        
        # Add digits
        for digit in self.digits:
            if digit not in self.word_to_idx:
                self.word_to_idx[digit] = current_idx
                self.idx_to_word[current_idx] = digit
                current_idx += 1
        
        # Add common suffixes and prefixes
        for suffix in self.russian_suffixes:
            if suffix not in self.word_to_idx and current_idx < self.vocab_size:
                self.word_to_idx[suffix] = current_idx
                self.idx_to_word[current_idx] = suffix
                current_idx += 1
        
        for prefix in self.russian_prefixes:
            if prefix not in self.word_to_idx and current_idx < self.vocab_size:
                self.word_to_idx[prefix] = current_idx
                self.idx_to_word[current_idx] = prefix
                current_idx += 1
        
        # Fill remaining slots with generated words
        self._generate_additional_words(current_idx)
    
    def _generate_additional_words(self, start_idx: int):
        """Generate additional words to fill vocabulary"""
        current_idx = start_idx
        
        # Generate words with common patterns
        consonants = 'бвгджзклмнпрстфхцчшщ'
        vowels = 'аеиоуыэюя'
        
        # Generate 2-4 letter combinations
        for length in range(2, 5):
            if current_idx >= self.vocab_size:
                break
                
            for i in range(min(100, self.vocab_size - current_idx)):
                if length == 2:
                    word = consonants[i % len(consonants)] + vowels[i % len(vowels)]
                elif length == 3:
                    word = (consonants[i % len(consonants)] + 
                           vowels[i % len(vowels)] + 
                           consonants[(i + 1) % len(consonants)])
                else:
                    word = (consonants[i % len(consonants)] + 
                           vowels[i % len(vowels)] + 
                           consonants[(i + 1) % len(consonants)] + 
                           vowels[(i + 1) % len(vowels)])
                
                if word not in self.word_to_idx:
                    self.word_to_idx[word] = current_idx
                    self.idx_to_word[current_idx] = word
                    current_idx += 1
                    
                    if current_idx >= self.vocab_size:
                        break
    
    def build_vocabulary(self, texts: List[str]):
        """
        Build vocabulary from a list of Russian texts
        
        Args:
            texts: List of text strings
        """
        # Count word frequencies
        word_pattern = re.compile(r'[а-яё]+|[А-ЯЁ][а-яё]*|[0-9]+|[.,!?;:()\[\]{}"\'\-—–…«»„"''""№%@#$^&*+=<>/\\|~`]')
        
        for text in texts:
            # Normalize text
            text = unicodedata.normalize('NFKC', text.lower())
            
            # Find all words and tokens
            tokens = word_pattern.findall(text)
            
            # Update frequency counter
            self.word_freq.update(tokens)
        
        # Build vocabulary from most frequent words
        most_common = self.word_freq.most_common(self.vocab_size - len(self.special_tokens))
        
        current_idx = len(self.special_tokens)
        for word, freq in most_common:
            if freq >= self.min_freq and word not in self.word_to_idx:
                self.word_to_idx[word] = current_idx
                self.idx_to_word[current_idx] = word
                current_idx += 1
        
        # If we don't have enough words, add common Russian words
        if len(self.word_to_idx) < self.vocab_size:
            for word in self.common_russian_words:
                if word not in self.word_to_idx and len(self.word_to_idx) < self.vocab_size:
                    self.word_to_idx[word] = current_idx
                    self.idx_to_word[current_idx] = word
                    current_idx += 1
    
    def tokenize_text(self, text: str) -> List[int]:
        """
        Tokenize text into vocabulary indices
        
        Args:
            text: Input text
            
        Returns:
            List of token indices
        """
        word_pattern = re.compile(r'[а-яё]+|[А-ЯЁ][а-яё]*|[0-9]+|[.,!?;:()\[\]{}"\'\-—–…«»„"''""№%@#$^&*+=<>/\\|~`]')
        
        text = unicodedata.normalize('NFKC', text.lower())
        tokens = word_pattern.findall(text)
        
        token_ids = []
        for token in tokens:
            if token in self.word_to_idx:
                token_ids.append(self.word_to_idx[token])
            else:
                token_ids.append(self.special_tokens['<UNK>'])
        
        return token_ids
    
    def detokenize(self, token_ids: List[int]) -> str:
        """
        Convert token IDs back to text
        
        Args:
            token_ids: List of token IDs
            
        Returns:
            Reconstructed text
        """
        words = []
        for token_id in token_ids:
            if token_id in self.idx_to_word:
                word = self.idx_to_word[token_id]
                if word not in ['<PAD>', '<SOS>', '<EOS>', '<UNK>']:
                    words.append(word)
        
        # Simple reconstruction with spaces
        return ' '.join(words)
    
    def get_word_index(self, word: str) -> int:
        """Get index for a word"""
        return self.word_to_idx.get(word.lower(), self.special_tokens['<UNK>'])
    
    def get_word_from_index(self, index: int) -> str:
        """Get word from index"""
        return self.idx_to_word.get(index, '<UNK>')
    
    def save_vocabulary(self, filepath: str):
        """Save vocabulary to file"""
        vocab_data = {
            'word_to_idx': self.word_to_idx,
            'idx_to_word': self.idx_to_word,
            'word_freq': self.word_freq,
            'vocab_size': self.vocab_size,
            'min_freq': self.min_freq,
            'special_tokens': self.special_tokens
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(vocab_data, f)
    
    def load_vocabulary(self, filepath: str):
        """Load vocabulary from file"""
        with open(filepath, 'rb') as f:
            vocab_data = pickle.load(f)
        
        self.word_to_idx = vocab_data['word_to_idx']
        self.idx_to_word = vocab_data['idx_to_word']
        self.word_freq = vocab_data['word_freq']
        self.vocab_size = vocab_data['vocab_size']
        self.min_freq = vocab_data['min_freq']
        self.special_tokens = vocab_data['special_tokens']
    
    def get_vocabulary_stats(self) -> Dict:
        """Get vocabulary statistics"""
        russian_words = sum(1 for word in self.word_to_idx.keys() 
                           if any(c in self.russian_alphabet for c in word))
        
        punctuation_count = sum(1 for word in self.word_to_idx.keys() 
                               if word in self.punctuation)
        
        digit_count = sum(1 for word in self.word_to_idx.keys() 
                         if word.isdigit())
        
        return {
            'total_words': len(self.word_to_idx),
            'russian_words': russian_words,
            'punctuation_marks': punctuation_count,
            'digits': digit_count,
            'special_tokens': len(self.special_tokens),
            'most_frequent_words': self.word_freq.most_common(10) if self.word_freq else [],
            'vocabulary_coverage': len(self.word_to_idx) / self.vocab_size * 100
        }
    
    def contains_word(self, word: str) -> bool:
        """Check if word is in vocabulary"""
        return word.lower() in self.word_to_idx
    
    def get_similar_words(self, word: str, max_results: int = 10) -> List[str]:
        """Find similar words in vocabulary (simple string matching)"""
        word = word.lower()
        similar = []
        
        for vocab_word in self.word_to_idx.keys():
            if vocab_word.startswith(word) or word in vocab_word:
                similar.append(vocab_word)
                
                if len(similar) >= max_results:
                    break
        
        return similar
