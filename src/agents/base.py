from abc import ABC, abstractmethod
from typing import Dict, Any, List
from src.llm.base import BaseLLM
from src.retrieval.vector_db import VectorDB

class BaseAgent(ABC):
    def __init__(self, llm: BaseLLM, vector_db: VectorDB):
        self.llm = llm
        self.vector_db = vector_db
        
    @abstractmethod
    def run(self, query: str) -> Dict[str, Any]:
        """
        Execute the agent on a query.
        Returns a dictionary containing at least:
        - 'answer': the final generated answer
        - 'retrieved_docs': list of documents retrieved
        - 'reasoning_steps': (optional) steps taken during generation
        """
        pass
