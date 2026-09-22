import os 
from app.config import *
from app.llm.prompts import PROMPTS, get_prompt, get_system_prompt
import json
from openai import OpenAI

class Llm():
    def __init__(self, model, task, **data):
        self.model = model["model"]
        self.base_url = model["base_url"]
        self.client = OpenAI(
            base_url=self.base_url,
            api_key="not-needed"
        )
        self.task = task
        self.data = data
    
    def system_message(self):
        try:            
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": get_system_prompt(self.task)
                    },
                    {
                        "role": "user",
                        "content": get_prompt(self.task, **self.data)
                    }
                ],
                model=self.model,
                max_tokens=int(os.getenv("MAX_TOKENS")),
                temperature=1,
                top_p=1,
                stop=None
            )
            return chat_completion
        except Exception as e:
            print(f"Error processing groq: {e}")
            return False