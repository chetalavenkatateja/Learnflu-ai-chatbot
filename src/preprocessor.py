"""
============================================================
  Learnflu AI Chatbot - NLP Preprocessing Module
  File: src/preprocessor.py
  Description:
      Handles all text preprocessing tasks including:
      - Lowercasing
      - Punctuation removal
      - Tokenization
      - Stopword removal
      - Stemming (Porter algorithm, pure Python)
============================================================
"""

import re
import string


# ── English stopwords (built-in list – no NLTK required) ──
STOP_WORDS = {
    'a','an','the','is','it','in','on','at','to','for','of','and','or',
    'but','not','with','this','that','these','those','are','was','were',
    'be','been','being','have','has','had','do','does','did','will',
    'would','could','should','may','might','can','i','me','my','myself',
    'we','our','you','your','he','him','his','she','her','they','them',
    'their','what','which','who','how','when','where','why','all','just',
    'so','if','from','up','about','into','than','then','because','as',
    'by','its','also','too','very','s','t','re','ve','ll','d','m'
}


# ── Minimal Porter Stemmer (pure Python) ──────────────────

class PorterStemmer:
    """
    Lightweight implementation of the Porter Stemming algorithm.
    Reduces English words to their root form.
    Example: 'running' → 'run', 'cities' → 'citi'
    """

    def _has_vowel(self, stem):
        return any(c in 'aeiou' for c in stem)

    def _measure(self, stem):
        """Count VC sequences (consonant-vowel transitions)."""
        pattern = re.sub(r'[aeiou]+', 'V', re.sub(r'[^aeiou]+', 'C', stem))
        return pattern.count('VC')

    def stem(self, word: str) -> str:
        word = word.lower()
        if len(word) <= 2:
            return word

        # Step 1a
        if word.endswith('sses'):
            word = word[:-2]
        elif word.endswith('ies'):
            word = word[:-2]
        elif word.endswith('s') and not word.endswith('ss'):
            word = word[:-1]

        # Step 1b
        if word.endswith('eed'):
            if self._measure(word[:-3]) > 0:
                word = word[:-1]
        elif word.endswith('ed') and self._has_vowel(word[:-2]):
            word = word[:-2]
            for suf, rep in [('at','ate'),('bl','ble'),('iz','ize')]:
                if word.endswith(suf):
                    word += rep[len(suf):]
                    break
        elif word.endswith('ing') and self._has_vowel(word[:-3]):
            word = word[:-3]

        # Step 1c
        if word.endswith('y') and self._has_vowel(word[:-1]):
            word = word[:-1] + 'i'

        # Step 2
        suffixes_2 = [
            ('ational','ate'),('tional','tion'),('enci','ence'),
            ('anci','ance'),('izer','ize'),('bli','ble'),
            ('alli','al'),('entli','ent'),('eli','e'),
            ('ousli','ous'),('ization','ize'),('ation','ate'),
            ('ator','ate'),('alism','al'),('iveness','ive'),
            ('fulness','ful'),('ousness','ous'),('aliti','al'),
            ('iviti','ive'),('biliti','ble'),
        ]
        for suf, rep in suffixes_2:
            if word.endswith(suf) and self._measure(word[:-len(suf)]) > 0:
                word = word[:-len(suf)] + rep
                break

        # Step 5a
        if word.endswith('e'):
            stem = word[:-1]
            if self._measure(stem) > 1:
                word = stem

        return word


STEMMER = PorterStemmer()


# ── Core preprocessing functions ──────────────────────────

def to_lowercase(text: str) -> str:
    """Convert all characters to lowercase."""
    return text.lower()


def remove_punctuation(text: str) -> str:
    """Strip punctuation marks."""
    return text.translate(str.maketrans('', '', string.punctuation))


def remove_special_characters(text: str) -> str:
    """Remove non-alphanumeric characters (keep spaces)."""
    return re.sub(r'[^a-zA-Z0-9\s]', '', text)


def tokenize(text: str) -> list:
    """
    Split text into word tokens using whitespace splitting.
    Example: "What is AI?" → ['What', 'is', 'AI']
    """
    return text.split()


def remove_stopwords(tokens: list) -> list:
    """Remove common English stopwords."""
    return [t for t in tokens if t not in STOP_WORDS]


def stem_tokens(tokens: list) -> list:
    """Apply Porter Stemming to reduce words to root form."""
    return [STEMMER.stem(t) for t in tokens]


# ── Main pipeline ──────────────────────────────────────────

def preprocess(text: str) -> str:
    """
    Full NLP preprocessing pipeline:
      1. Lowercase
      2. Remove punctuation & special characters
      3. Tokenize
      4. Remove stopwords
      5. Stem
      6. Rejoin into a single clean string

    Parameters
    ----------
    text : str  – raw input sentence

    Returns
    -------
    str – cleaned, normalised string ready for TF-IDF vectorisation
    """
    text   = to_lowercase(text)
    text   = remove_punctuation(text)
    text   = remove_special_characters(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = stem_tokens(tokens)
    return ' '.join(tokens)


# ── Demo ───────────────────────────────────────────────────

if __name__ == '__main__':
    samples = [
        "Who is the Prime Minister of India?",
        "How can I build a startup?",
        "What is Artificial Intelligence?",
        "Which sectors will BOOM in the next 10 years???",
    ]

    print("=" * 60)
    print("   NLP Preprocessing Demo – Learnflu AI Chatbot")
    print("=" * 60)
    for s in samples:
        print(f"\nOriginal  : {s}")
        print(f"Processed : {preprocess(s)}")
    print("\n" + "=" * 60)
    print("Preprocessing module loaded successfully.")
