from typing import Dict, Any
from src.agents.base import BaseAgent

class SimpleRAGAgent(BaseAgent):
    def run(self, query: str) -> Dict[str, Any]:
        # Step 1: Retrieve documents
        retrieved_docs = self.vector_db.retrieve(query, top_k=3)
        context = "\n\n".join([doc["content"] for doc in retrieved_docs])
        
        # Step 2: Generate answer
        system_prompt = """You are a helpful assistant. Answer the user's question based strictly on the provided context. If the context does not contain the answer, say "I don't know based on the provided context." Keep the answer concise."""
        
        prompt = f"Context:\n{context}\n\nQuestion:\n{query}\n\nAnswer:"
        
        answer = self.llm.generate(prompt=prompt, system_prompt=system_prompt)
        
        return {
            "answer": answer,
            "retrieved_docs": [doc["content"] for doc in retrieved_docs],
            "reasoning_steps": ["Retrieved documents", "Generated answer directly"]
        }
