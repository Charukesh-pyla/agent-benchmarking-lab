from datasets import load_dataset
from pydantic import BaseModel
from typing import List, Dict, Any
from src.utils.logger import logger
from src.config import Config

class QAItem(BaseModel):
    id: str
    context: str
    question: str
    answers: List[str]

class DataLoader:
    def __init__(self, num_samples: int = Config.NUM_QUERIES):
        self.num_samples = num_samples
        self.dataset_name = "squad"

    def load_data(self) -> List[QAItem]:
        logger.info(f"Loading {self.num_samples} samples from {self.dataset_name} dataset...")
        try:
            # We use the validation split for benchmarking
            dataset = load_dataset(self.dataset_name, split="validation")
            
            # Subsample
            # Limit to num_samples if the dataset has more
            if len(dataset) > self.num_samples:
                # Use a fixed seed for reproducible subset selection
                dataset = dataset.shuffle(seed=42).select(range(self.num_samples))
                
            qa_items = []
            for item in dataset:
                qa_items.append(
                    QAItem(
                        id=item["id"],
                        context=item["context"],
                        question=item["question"],
                        answers=item["answers"]["text"]
                    )
                )
            
            logger.info(f"Successfully loaded {len(qa_items)} QA items.")
            return qa_items
            
        except Exception as e:
            logger.error(f"Error loading dataset: {str(e)}")
            raise e

    def get_corpus(self, qa_items: List[QAItem]) -> List[str]:
        """Extract unique contexts to form the retrieval corpus."""
        # Using a dictionary to maintain uniqueness while preserving order (Python 3.7+)
        unique_contexts = list(dict.fromkeys([item.context for item in qa_items]))
        logger.info(f"Extracted {len(unique_contexts)} unique contexts for the corpus.")
        return unique_contexts
