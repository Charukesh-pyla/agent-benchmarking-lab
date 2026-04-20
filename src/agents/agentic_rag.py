import json
import re
from typing import Dict, Any, List
from src.agents.base import BaseAgent
from src.utils.logger import logger

class AgenticRAGAgent(BaseAgent):
    def run(self, query: str) -> Dict[str, Any]:
        """
        Agentic RAG loop (ReAct style):
        1. Reason about the query.
        2. Decide if retrieval is needed.
        3. Retrieve.
        4. Refine/Evaluate context.
        5. Answer.
        """
        reasoning_steps = []
        retrieved_docs = []
        
        # Step 1: Initial Thought & Retrieval Planning
        system_prompt = """You are an intelligent agent resolving user queries. 
You must output a JSON object containing your thought process and an action.
The action can be "Retrieve" or "Answer". If "Retrieve", provide a "search_query". If "Answer", provide the "final_answer".
Format your response strictly as JSON:
{
    "thought": "your reasoning here",
    "action": "Retrieve",
    "search_query": "the search string"
}
OR
{
    "thought": "your reasoning here",
    "action": "Answer",
    "final_answer": "the answer"
}"""
        
        # First iteration: ask the agent what to do
        prompt_iter_1 = f"User Question: {query}"
        response_1 = self.llm.generate(prompt=prompt_iter_1, system_prompt=system_prompt)
        
        try:
            # Parse JSON safely
            match = re.search(r'\{.*\}', response_1, re.DOTALL)
            if match:
                res_dict = json.loads(match.group(0))
            else:
                res_dict = json.loads(response_1)
            reasoning_steps.append(f"Thought 1: {res_dict.get('thought')}")
        except Exception as e:
            logger.warning(f"Failed to parse JSON from agent: {response_1}")
            res_dict = {"action": "Retrieve", "search_query": query}
            reasoning_steps.append("Thought 1: Fallback to direct retrieval.")
            
        action = res_dict.get("action", "Retrieve")
        
        # Step 2 & 3: Execute Action
        if action == "Retrieve":
            search_query = res_dict.get("search_query", query)
            reasoning_steps.append(f"Action: Retrieve using query '{search_query}'")
            
            docs = self.vector_db.retrieve(search_query, top_k=3)
            retrieved_docs = [doc["content"] for doc in docs]
            context = "\n\n".join(retrieved_docs)
            
            # Step 4 & 5: Reason with context and Answer
            prompt_iter_2 = f"User Question: {query}\n\nRetrieved Context:\n{context}\n\nAnalyze the context and provide the final answer. Output JSON with 'thought' and 'action'='Answer' and 'final_answer'."
            
            response_2 = self.llm.generate(prompt=prompt_iter_2, system_prompt=system_prompt)
            
            try:
                match = re.search(r'\{.*\}', response_2, re.DOTALL)
                if match:
                    res_dict_2 = json.loads(match.group(0))
                else:
                    res_dict_2 = json.loads(response_2)
                reasoning_steps.append(f"Thought 2: {res_dict_2.get('thought')}")
                final_answer = res_dict_2.get("final_answer", "I could not formulate an answer.")
            except Exception:
                logger.warning("Failed to parse final JSON.")
                final_answer = response_2
                
        else:
            reasoning_steps.append("Action: Answered directly without retrieval.")
            final_answer = res_dict.get("final_answer", "")
            
        return {
            "answer": final_answer,
            "retrieved_docs": retrieved_docs,
            "reasoning_steps": reasoning_steps
        }
