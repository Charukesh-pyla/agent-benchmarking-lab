import litellm
from typing import List, Dict, Any, Optional
from src.llm.base import BaseLLM
from src.utils.logger import logger

class LiteLLMProvider(BaseLLM):
    def __init__(self, model_name: str, temperature: float = 0.0):
        self.model_name = model_name
        self.temperature = temperature
        logger.info(f"Initialized LiteLLMProvider with model: {self.model_name}")

    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        return self.chat(messages, **kwargs)

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        temp = kwargs.get("temperature", self.temperature)
        try:
            response = litellm.completion(
                model=self.model_name,
                messages=messages,
                temperature=temp,
                **kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error calling LiteLLM for model {self.model_name}: {str(e)}")
            return f"Error: {str(e)}"
