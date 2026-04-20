import json
import re
from src.llm.base import BaseLLM
from src.utils.logger import logger

class LLMJudge:
    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def evaluate(self, question: str, ground_truth: str, generated_answer: str) -> dict:
        """
        Use an LLM to judge the generated answer against the ground truth.
        Evaluates on: Correctness, Completeness, Reasoning Quality.
        """
        system_prompt = """You are an impartial judge evaluating an AI agent's answer to a question.
You will be provided with the Question, the Ground Truth answer, and the Agent's Answer.
Please evaluate the Agent's Answer on three criteria:
1. Correctness (1-5): Does the answer state the same core facts as the ground truth?
2. Completeness (1-5): Does the answer cover all aspects of the question and ground truth?
3. Reasoning Quality (1-5): Is the answer logically sound, clear, and well-structured?

Output your evaluation strictly as a JSON object:
{
    "correctness": <int>,
    "completeness": <int>,
    "reasoning_quality": <int>,
    "explanation": "<brief justification>"
}"""

        prompt = f"Question: {question}\nGround Truth: {ground_truth}\nAgent's Answer: {generated_answer}\n\nEvaluate:"
        
        response = self.llm.generate(prompt=prompt, system_prompt=system_prompt)
        
        try:
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                eval_dict = json.loads(match.group(0))
            else:
                eval_dict = json.loads(response)
                
            # Ensure keys exist
            return {
                "correctness": int(eval_dict.get("correctness", 0)),
                "completeness": int(eval_dict.get("completeness", 0)),
                "reasoning_quality": int(eval_dict.get("reasoning_quality", 0)),
                "explanation": eval_dict.get("explanation", "")
            }
        except Exception as e:
            logger.error(f"Failed to parse LLM judge response: {str(e)}")
            return {
                "correctness": 0,
                "completeness": 0,
                "reasoning_quality": 0,
                "explanation": f"Parse error: {str(e)}"
            }
