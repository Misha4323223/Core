import pandas as pd
import json
import re
from typing import List, Tuple, Dict, Optional
import unicodedata
from pathlib import Path

class DialogueDataHandler:
    """
    Handler for processing dialogue data in various formats
    """
    
    def __init__(self):
        self.supported_formats = ['.txt', '.csv', '.json', '.tsv']
        
        # Dialogue patterns for different formats
        self.dialogue_patterns = {
            'dash_format': re.compile(r'^-\s*(.+)'),  # - Hello
            'speaker_format': re.compile(r'^([A-Za-zА-Яё]+):\s*(.+)'),  # Speaker: Hello
            'numbered_format': re.compile(r'^\d+\.\s*(.+)'),  # 1. Hello
            'quote_format': re.compile(r'^["""](.+?)["""]'),  # "Hello"
        }
    
    def load_data(self, file_path: str) -> List[Tuple[str, str]]:
        """
        Load dialogue data from file
        
        Args:
            file_path: Path to the data file
            
        Returns:
            List of (input, response) dialogue pairs
        """
        path_obj = Path(file_path)
        
        if not path_obj.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = path_obj.suffix.lower()
        
        if extension == '.txt':
            return self.load_text_file(path_obj)
        elif extension == '.csv':
            return self.load_csv_file(path_obj)
        elif extension == '.json':
            return self.load_json_file(path_obj)
        elif extension == '.tsv':
            return self.load_tsv_file(path_obj)
        else:
            raise ValueError(f"Unsupported file format: {extension}")
    
    def load_text_file(self, file_path: Path) -> List[Tuple[str, str]]:
        """Load dialogues from text file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return self.parse_text_dialogues(content)
    
    def load_csv_file(self, file_path: Path) -> List[Tuple[str, str]]:
        """Load dialogues from CSV file"""
        df = pd.read_csv(file_path)
        return self.parse_csv_dialogues(df)
    
    def load_json_file(self, file_path: Path) -> List[Tuple[str, str]]:
        """Load dialogues from JSON file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return self.parse_json_dialogues(data)
    
    def load_tsv_file(self, file_path: Path) -> List[Tuple[str, str]]:
        """Load dialogues from TSV file"""
        df = pd.read_csv(file_path, sep='\t')
        return self.parse_csv_dialogues(df)
    
    def parse_text_dialogues(self, content: str) -> List[Tuple[str, str]]:
        """
        Parse dialogues from plain text
        
        Supports multiple formats:
        - Line by line alternating
        - Speaker: format
        - Dash format
        - Empty line separated
        """
        content = self.clean_text(content)
        dialogues = []
        
        # Try different parsing methods
        
        # Method 1: Empty line separated dialogues
        dialogue_blocks = content.split('\n\n')
        if len(dialogue_blocks) > 1:
            for block in dialogue_blocks:
                pairs = self._parse_dialogue_block(block)
                dialogues.extend(pairs)
        
        # Method 2: Line by line alternating
        if not dialogues:
            lines = [line.strip() for line in content.split('\n') if line.strip()]
            for i in range(0, len(lines) - 1, 2):
                if i + 1 < len(lines):
                    input_text = self._clean_dialogue_line(lines[i])
                    response_text = self._clean_dialogue_line(lines[i + 1])
                    
                    if input_text and response_text:
                        dialogues.append((input_text, response_text))
        
        return dialogues
    
    def parse_csv_dialogues(self, df: pd.DataFrame) -> List[Tuple[str, str]]:
        """Parse dialogues from CSV DataFrame"""
        dialogues = []
        
        # Try to identify input/response columns
        columns = df.columns.tolist()
        
        # Common column name patterns
        input_patterns = ['input', 'question', 'query', 'user', 'prompt', 'context']
        response_patterns = ['output', 'answer', 'response', 'bot', 'reply', 'target']
        
        input_col = None
        response_col = None
        
        # Find input column
        for col in columns:
            col_lower = col.lower()
            if any(pattern in col_lower for pattern in input_patterns):
                input_col = col
                break
        
        # Find response column
        for col in columns:
            col_lower = col.lower()
            if any(pattern in col_lower for pattern in response_patterns):
                response_col = col
                break
        
        # If specific columns not found, use first two columns
        if input_col is None and len(columns) >= 2:
            input_col = columns[0]
        if response_col is None and len(columns) >= 2:
            response_col = columns[1]
        
        if input_col and response_col:
            for _, row in df.iterrows():
                input_text = str(row[input_col]).strip()
                response_text = str(row[response_col]).strip()
                
                if input_text and response_text and input_text != 'nan' and response_text != 'nan':
                    dialogues.append((input_text, response_text))
        
        return dialogues
    
    def parse_json_dialogues(self, data) -> List[Tuple[str, str]]:
        """Parse dialogues from JSON data"""
        dialogues = []
        
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    # Try common JSON structures
                    if 'input' in item and 'output' in item:
                        dialogues.append((item['input'], item['output']))
                    elif 'question' in item and 'answer' in item:
                        dialogues.append((item['question'], item['answer']))
                    elif 'user' in item and 'bot' in item:
                        dialogues.append((item['user'], item['bot']))
                    elif 'prompt' in item and 'response' in item:
                        dialogues.append((item['prompt'], item['response']))
                elif isinstance(item, list) and len(item) >= 2:
                    dialogues.append((str(item[0]), str(item[1])))
        
        elif isinstance(data, dict):
            # Single dialogue or conversation format
            if 'dialogues' in data:
                return self.parse_json_dialogues(data['dialogues'])
            elif 'conversations' in data:
                return self.parse_json_dialogues(data['conversations'])
        
        return dialogues
    
    def _parse_dialogue_block(self, block: str) -> List[Tuple[str, str]]:
        """Parse a single dialogue block"""
        lines = [line.strip() for line in block.split('\n') if line.strip()]
        dialogues = []
        
        # Speaker format: Name: Message
        speaker_lines = []
        for line in lines:
            match = self.dialogue_patterns['speaker_format'].match(line)
            if match:
                speaker_lines.append((match.group(1), match.group(2)))
        
        if len(speaker_lines) >= 2:
            for i in range(0, len(speaker_lines) - 1, 2):
                if i + 1 < len(speaker_lines):
                    dialogues.append((speaker_lines[i][1], speaker_lines[i + 1][1]))
        
        # If no speaker format, try alternating lines
        elif len(lines) >= 2:
            for i in range(0, len(lines) - 1, 2):
                if i + 1 < len(lines):
                    input_text = self._clean_dialogue_line(lines[i])
                    response_text = self._clean_dialogue_line(lines[i + 1])
                    
                    if input_text and response_text:
                        dialogues.append((input_text, response_text))
        
        return dialogues
    
    def _clean_dialogue_line(self, line: str) -> str:
        """Clean a single dialogue line"""
        line = line.strip()
        
        # Remove dash prefix
        match = self.dialogue_patterns['dash_format'].match(line)
        if match:
            line = match.group(1).strip()
        
        # Remove numbered prefix
        match = self.dialogue_patterns['numbered_format'].match(line)
        if match:
            line = match.group(1).strip()
        
        # Remove quotes
        match = self.dialogue_patterns['quote_format'].match(line)
        if match:
            line = match.group(1).strip()
        
        # Remove speaker prefix if still present
        match = self.dialogue_patterns['speaker_format'].match(line)
        if match:
            line = match.group(2).strip()
        
        return line
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Normalize unicode
        text = unicodedata.normalize('NFKC', text)
        
        # Replace multiple whitespaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove excessive punctuation
        text = re.sub(r'[.]{3,}', '...', text)
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)
        
        return text.strip()
    
    def generate_sample_data(self, num_dialogues: int = 8000) -> List[Tuple[str, str]]:
        """
        Generate sample Russian dialogue data for testing
        
        Args:
            num_dialogues: Number of dialogues to generate
            
        Returns:
            List of sample dialogue pairs
        """
        # Sample Russian dialogue templates
        templates = [
            ("Привет!", "Привет! Как дела?"),
            ("Как дела?", "Хорошо, спасибо! А у тебя?"),
            ("Что делаешь?", "Работаю. А ты?"),
            ("Как погода?", "Сегодня хорошая погода."),
            ("Где ты живёшь?", "Я живу в Москве."),
            ("Сколько времени?", "Сейчас три часа дня."),
            ("Что ты ешь?", "Я ем борщ с хлебом."),
            ("Куда идёшь?", "Иду в магазин за продуктами."),
            ("Как зовут?", "Меня зовут Анна."),
            ("Сколько лет?", "Мне двадцать пять лет."),
            ("Что читаешь?", "Читаю интересную книгу."),
            ("Какая музыка нравится?", "Мне нравится классическая музыка."),
            ("Где работаешь?", "Работаю в IT компании."),
            ("Что изучаешь?", "Изучаю программирование."),
            ("Как добраться?", "Нужно ехать на метро."),
            ("Когда встретимся?", "Давай встретимся завтра."),
            ("Что подарить?", "Подари что-нибудь интересное."),
            ("Как готовить?", "Нужно следовать рецепту."),
            ("Где купить?", "Можно купить в интернет-магазине."),
            ("Что смотреть?", "Посмотри этот фильм."),
        ]
        
        # Generate variations
        dialogues = []
        
        for i in range(num_dialogues):
            template = templates[i % len(templates)]
            
            # Add some variations
            input_text = template[0]
            response_text = template[1]
            
            # Simple variations
            if i % 10 == 0:
                input_text = "А " + input_text.lower()
            elif i % 7 == 0:
                response_text = response_text + " Да."
            elif i % 5 == 0:
                input_text = input_text + " Скажи."
            
            dialogues.append((input_text, response_text))
        
        return dialogues
    
    def save_dialogues(self, dialogues: List[Tuple[str, str]], 
                      output_path: str, format_type: str = 'csv'):
        """
        Save dialogues to file
        
        Args:
            dialogues: List of dialogue pairs
            output_path: Output file path
            format_type: Output format ('csv', 'json', 'txt')
        """
        if format_type == 'csv':
            df = pd.DataFrame(dialogues, columns=['input', 'response'])
            df.to_csv(output_path, index=False, encoding='utf-8')
        
        elif format_type == 'json':
            data = [{'input': inp, 'output': resp} for inp, resp in dialogues]
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        
        elif format_type == 'txt':
            with open(output_path, 'w', encoding='utf-8') as f:
                for inp, resp in dialogues:
                    f.write(f"{inp}\n{resp}\n\n")
    
    def get_data_statistics(self, dialogues: List[Tuple[str, str]]) -> Dict:
        """Get statistics about dialogue data"""
        if not dialogues:
            return {}
        
        input_lengths = [len(inp.split()) for inp, _ in dialogues]
        response_lengths = [len(resp.split()) for _, resp in dialogues]
        
        stats = {
            'total_dialogues': len(dialogues),
            'avg_input_length': sum(input_lengths) / len(input_lengths),
            'avg_response_length': sum(response_lengths) / len(response_lengths),
            'max_input_length': max(input_lengths),
            'max_response_length': max(response_lengths),
            'min_input_length': min(input_lengths),
            'min_response_length': min(response_lengths),
        }
        
        return stats
    
    def filter_dialogues(self, dialogues: List[Tuple[str, str]], 
                        min_length: int = 3, max_length: int = 100) -> List[Tuple[str, str]]:
        """Filter dialogues by length constraints"""
        filtered = []
        
        for inp, resp in dialogues:
            inp_words = len(inp.split())
            resp_words = len(resp.split())
            
            if (min_length <= inp_words <= max_length and 
                min_length <= resp_words <= max_length):
                filtered.append((inp, resp))
        
        return filtered
