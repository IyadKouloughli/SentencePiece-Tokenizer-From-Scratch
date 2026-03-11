# tokenizer/unigram_trainer.py
import math
from collections import Counter
import json
from pathlib import Path

def preprocess_text(text: str) -> str:
    """Convert text to UTF-8 bytes for proper handling like SentencePiece"""
    # SentencePiece normalizes Unicode and handles it at byte level
    return text.encode('utf-8').decode('utf-8', errors='replace')

def train_unigram(corpus_path, vocab_size=32000, max_iterations=10):
    """
    Trains a Unigram Language Model Tokenizer following SentencePiece algorithm.
    """
    print("  [Step 1/3] Initializing Vocabulary...")

    # Read corpus and collect all words
    word_freqs = Counter()
    SPIECE_UNDERLINE = '\u2581' # U+2581 Lower One Eighth Block

    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            # Preprocess line
            line = preprocess_text(line.strip())
            if not line:
                continue

            # SentencePiece: spaces become SPIECE_UNDERLINE, which gets prepended to words
            words = line.split()
            for i, word in enumerate(words):
                if word:
                    # All words get SPIECE_UNDERLINE prefix (SentencePiece style)
                    sp_word = SPIECE_UNDERLINE + word
                    word_freqs[sp_word] += 1

    # SentencePiece initialization: collect ALL possible substrings
    substring_freqs = Counter()

    for word, freq in word_freqs.items():
        chars = list(word)
        n = len(chars)
        # Extract ALL substrings (not just up to length 8)
        for i in range(n):
            for j in range(i+1, n+1):  # All possible substrings
                substr = "".join(chars[i:j])
                substring_freqs[substr] += freq

    # Start with all characters + most frequent substrings
    vocab_counts = Counter()

    # Add all characters first (required for SentencePiece)
    for word, freq in word_freqs.items():
        for char in word:
            vocab_counts[char] += freq

    # Add substrings to reach initial vocab size (SentencePiece uses much larger initial vocab)
    initial_vocab_size = min(len(substring_freqs), vocab_size * 8)  # Much larger initial vocab

    remaining_spots = initial_vocab_size - len(vocab_counts)
    if remaining_spots > 0:
        for substr, count in substring_freqs.most_common(remaining_spots):
            if len(substr) > 1:  # Only add substrings longer than 1 char
                vocab_counts[substr] = count
            
    # Convert to log probabilities (normalize properly)
    total_count = sum(vocab_counts.values())
    vocab = {token: math.log(count / total_count) for token, count in vocab_counts.items()}

    print("  [Step 2/3] Running Expectation-Maximization...")
    for iteration in range(max_iterations):
        print(f"    EM Iteration {iteration+1}/{max_iterations} (Vocab Size: {len(vocab)})")

        # E-Step: Calculate expected counts for each token using Viterbi
        expected_counts = Counter()
        
        # Pre-compute max length for efficiency
        max_len = min(max(len(token) for token in vocab.keys()) if vocab else 1, 32)

        for word, freq in word_freqs.items():
            # Use Viterbi segmentation (SentencePiece approach)
            best_segmentation = segment_word_viterbi_fast(word, vocab, max_len)

            # Count token usage in best segmentation
            for token in best_segmentation:
                expected_counts[token] += freq

        # M-Step: Update probabilities
        total_expected = sum(expected_counts.values())
        if total_expected == 0:
            break

        new_vocab = {}
        for token, count in expected_counts.items():
            if count > 0:
                new_vocab[token] = math.log(count / total_expected)

        vocab = new_vocab

        # SentencePiece-style pruning: keep only top-k most probable tokens
        if len(vocab) > vocab_size:
            # Sort by log probability (higher = better)
            sorted_tokens = sorted(vocab.items(), key=lambda x: x[1], reverse=True)
            # Keep only the top vocab_size tokens
            vocab = dict(sorted_tokens[:vocab_size])

            # Re-normalize probabilities
            total_prob = sum(math.exp(score) for score in vocab.values())
            log_total = math.log(total_prob)
            vocab = {token: score - log_total for token, score in vocab.items()}

    print("  [Step 3/3] Finalizing Vocabulary...")
    # Return mapping of token -> log probabilities, sorted by probability descending
    sorted_vocab = dict(sorted(vocab.items(), key=lambda item: item[1], reverse=True))

    return sorted_vocab


def segment_word_viterbi_fast(word: str, vocab: dict, max_len: int) -> list:
    """Segment a word using Viterbi algorithm (like SentencePiece)"""
    if not word:
        return []

    n = len(word)
    dp = [float('-inf')] * (n + 1)
    dp[0] = 0.0
    backpointers = [-1] * (n + 1)

    for i in range(1, n + 1):
        # Try all possible token lengths
        for length in range(1, min(i + 1, max_len + 1)):
            j = i - length
            subword = word[j:i]
            if subword in vocab:
                score = dp[j] + vocab[subword]
                if score > dp[i]:
                    dp[i] = score
                    backpointers[i] = j

    # Reconstruct segmentation
    if dp[n] == float('-inf'):
        # Fallback: split into individual characters
        return list(word)

    segmentation = []
    current = n
    while current > 0:
        prev = backpointers[current]
        if prev == -1:
            break
        segmentation.append(word[prev:current])
        current = prev

    return segmentation[::-1]


def segment_word_viterbi(word: str, vocab: dict) -> list:
    """Segment a word using Viterbi algorithm (like SentencePiece)"""
    if not word:
        return []

    n = len(word)
    dp = [float('-inf')] * (n + 1)
    dp[0] = 0.0
    backpointers = [-1] * (n + 1)

    max_len = max(len(token) for token in vocab.keys()) if vocab else 1

    for i in range(1, n + 1):
        for j in range(max(0, i - max_len), i):
            subword = word[j:i]
            if subword in vocab:
                score = dp[j] + vocab[subword]
                if score > dp[i]:
                    dp[i] = score
                    backpointers[i] = j

    # Reconstruct segmentation
    if dp[n] == float('-inf'):
        # Fallback: split into individual characters
        return list(word)

    segmentation = []
    current = n
    while current > 0:
        prev = backpointers[current]
        if prev == -1:
            break
        segmentation.append(word[prev:current])
        current = prev

    return segmentation[::-1]
