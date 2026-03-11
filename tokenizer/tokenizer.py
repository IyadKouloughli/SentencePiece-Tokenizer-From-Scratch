# tokenizer/tokenizer.py
import json
from pathlib import Path
from typing import List, Union, Dict, Tuple

class CustomUnigramTokenizer:
    """
    Production-ready Unigram Tokenizer that uses the Viterbi algorithm for decoding.
    """
    UNK_TOKEN = "[UNK]"
    PAD_TOKEN = "[PAD]"
    BOS_TOKEN = "[BOS]"
    EOS_TOKEN = "[EOS]"
    SPIECE_UNDERLINE = "\u2581" # U+2581 Lower One Eighth Block

    def __init__(self, vocab: Dict[str, int] = None, scores: Dict[str, float] = None):
        """
        Initialize the tokenizer.
        """
        self.vocab = vocab or {}
        self.scores = scores or {}
        self.id_to_token = {id: token for token, id in self.vocab.items()}
        
        self._ensure_special_tokens()
        # Cap max_len to prevent O(n^2) behavior in Viterbi
        # Real SentencePiece also limits this for efficiency
        raw_max_len = max((len(k) for k in self.vocab.keys()), default=0)
        self.max_len = min(raw_max_len, 32)  # Cap at 32 characters for speed
        
        # Pre-compute vocab keys as frozenset for O(1) lookups
        self.vocab_keys = frozenset(self.vocab.keys())

    def _ensure_special_tokens(self):
        special_tokens = {
            self.UNK_TOKEN: 0,
            self.PAD_TOKEN: 1,
            self.BOS_TOKEN: 2,
            self.EOS_TOKEN: 3
        }
        
        max_id = max(self.vocab.values()) if self.vocab else -1
        min_score = min(self.scores.values()) if self.scores else -100.0
        
        for token, default_id in special_tokens.items():
            if token not in self.vocab:
                new_id = default_id if default_id > max_id else max_id + 1
                self.vocab[token] = new_id
                self.id_to_token[new_id] = token
                self.scores[token] = min_score
                max_id = max(max_id, new_id)

    def encode_word(self, word: str) -> List[str]:
        """Segment a word using Viterbi algorithm with proper Unicode handling"""
        if not word:
            return []

        # Preprocess word (SentencePiece-style Unicode handling)
        word = word.encode('utf-8').decode('utf-8', errors='replace')

        n = len(word)
        if n == 0:
            return []

        # Handle very long sequences by chunking (SentencePiece optimization)
        # Chunk at space boundaries if text is long
        if n > 500:  # Smaller chunk threshold for faster processing
            chunks = []
            current_chunk = ""
            
            for char in word:
                current_chunk += char
                # Split at space markers
                if char == self.SPIECE_UNDERLINE and len(current_chunk) > 100:
                    chunk_tokens = self._encode_chunk(current_chunk)
                    chunks.extend(chunk_tokens)
                    current_chunk = ""
            
            # Encode remaining
            if current_chunk:
                chunk_tokens = self._encode_chunk(current_chunk)
                chunks.extend(chunk_tokens)
            
            return chunks

        return self._encode_chunk(word)

    def _encode_chunk(self, chunk: str) -> List[str]:
        """Encode a chunk using optimized Viterbi algorithm"""
        n = len(chunk)
        if n == 0:
            return []

        # Optimized Viterbi algorithm
        dp = [float('-inf')] * (n + 1)
        dp[0] = 0.0
        backpointers = [-1] * (n + 1)

        for i in range(1, n + 1):
            # Try longest tokens first (greedy approximation)
            for length in range(min(i, self.max_len), 0, -1):
                j = i - length
                subword = chunk[j:i]
                
                # Use frozenset for O(1) lookup instead of dict
                if subword in self.vocab_keys:
                    score = dp[j] + self.scores[subword]
                    if score > dp[i]:
                        dp[i] = score
                        backpointers[i] = j

        # Reconstruct segmentation
        if dp[n] == float('-inf'):
            # Fallback: split into individual characters
            return list(chunk)

        segmentation = []
        current = n
        while current > 0:
            prev = backpointers[current]
            if prev == -1:
                break
            segmentation.append(chunk[prev:current])
            current = prev

        return segmentation[::-1]

    def _tokens_to_ids(self, tokens: List[str]) -> List[int]:
        ids = []
        unk_id = self.vocab.get(self.UNK_TOKEN, 0)
        for token in tokens:
            ids.append(self.vocab.get(token, unk_id))
        return ids

    def encode(self, text: str, add_special_tokens: bool = False, 
               return_tokens: bool = False) -> Union[List[int], Tuple[List[int], List[str]]]:
        if not text or not text.strip():
            result = [] if not return_tokens else ([], [])
            if add_special_tokens:
                tokens = []
                if self.BOS_TOKEN in self.vocab:
                    tokens.append(self.BOS_TOKEN)
                if self.EOS_TOKEN in self.vocab:
                    tokens.append(self.EOS_TOKEN)
                token_ids = self._tokens_to_ids(tokens)
                return (token_ids, tokens) if return_tokens else token_ids
            return result
        
        # SentencePiece preprocessing: replace spaces with SPIECE_UNDERLINE
        # This is the key difference - spaces become part of the tokenization
        sp_text = text.replace(" ", self.SPIECE_UNDERLINE)
        
        # Tokenize the entire text as one unit (SentencePiece doesn't split by spaces first)
        tokens = self.encode_word(sp_text)
        
        if add_special_tokens:
            if self.BOS_TOKEN in self.vocab:
                tokens.insert(0, self.BOS_TOKEN)
            if self.EOS_TOKEN in self.vocab:
                tokens.append(self.EOS_TOKEN)
        
        token_ids = self._tokens_to_ids(tokens)
        return (token_ids, tokens) if return_tokens else token_ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        tokens = []
        for token_id in token_ids:
            token = self.id_to_token.get(token_id, self.UNK_TOKEN)
            if skip_special_tokens and token in [self.UNK_TOKEN, self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]:
                continue
            tokens.append(token)
        # Join all tokens
        text = "".join(tokens)
        # Replace SPIECE_UNDERLINE back to regular space
        text = text.replace(self.SPIECE_UNDERLINE, " ")
        # Strip leading space that SentencePiece adds
        if text.startswith(" "):
            text = text[1:]
            
        return text

    def get_vocab_size(self) -> int:
        return len(self.vocab)

    def save(self, save_directory: Union[str, Path]):
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        
        # Save as a list of [token, score] pairs (SentencePiece format)
        vocab_list = []
        # Sort by ID to maintain correct order
        sorted_items = sorted(self.vocab.items(), key=lambda x: x[1])
        for token, _ in sorted_items:
            # For special tokens without explicit scores, we default to 0.0 in format
            score = self.scores.get(token, 0.0) 
            vocab_list.append([token, score])
            
        with open(save_directory / "vocab.json", "w", encoding="utf-8") as f:
            json.dump(vocab_list, f, ensure_ascii=False, indent=2)
            
        config = {
            "vocab_size": len(self.vocab),
            "special_tokens": {
                "unk_token": self.UNK_TOKEN,
                "pad_token": self.PAD_TOKEN,
                "bos_token": self.BOS_TOKEN,
                "eos_token": self.EOS_TOKEN
            }
        }
        
        with open(save_directory / "tokenizer_config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
            
        print(f"Tokenizer saved to {save_directory}")

    @classmethod
    def load(cls, load_directory: Union[str, Path]) -> 'CustomUnigramTokenizer':
        load_directory = Path(load_directory)
        
        with open(load_directory / "vocab.json", "r", encoding="utf-8") as f:
            vocab_list = json.load(f)
            
        vocab = {}
        scores = {}
        
        for i, item in enumerate(vocab_list):
            if isinstance(item, list) and len(item) == 2:
                token, score = item
                vocab[token] = i
                scores[token] = score
            elif isinstance(item, str):
                # Fallback for older format if necessary
                vocab[item] = i
                scores[item] = 0.0
            else:
                 # Dictionary format vocab.json
                 # Not dealing with it here for simplicity
                 pass
            
        tokenizer = cls(vocab=vocab, scores=scores)
        print(f"Tokenizer loaded from {load_directory}")
        return tokenizer
