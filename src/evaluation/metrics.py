import re
from difflib import SequenceMatcher

def exact_match(prediction: str, ground_truth: str) -> float:
    """Calculates exact match score (0.0 or 1.0)."""
    def normalize_answer(s):
        """Lower text and remove punctuation, articles and extra whitespace."""
        def remove_articles(text):
            return re.sub(r'\b(a|an|the)\b', ' ', text)
        def white_space_fix(text):
            return ' '.join(text.split())
        def remove_punc(text):
            exclude = set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')
            return ''.join(ch for ch in text if ch not in exclude)
        def lower(text):
            return text.lower()
        return white_space_fix(remove_articles(remove_punc(lower(s))))

    norm_pred = normalize_answer(prediction)
    norm_gold = normalize_answer(ground_truth)
    
    return 1.0 if norm_pred == norm_gold else 0.0

def similarity_score(prediction: str, ground_truth: str) -> float:
    """Calculates string similarity ratio (0.0 to 1.0)."""
    return SequenceMatcher(None, prediction.lower(), ground_truth.lower()).ratio()
