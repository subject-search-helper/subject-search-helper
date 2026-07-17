from asyncio import taskgroups
import os 
from groq import Groq
from app.config import *
from app.llm.prompts import *

class Llm():
    def __init__(self, model, student_info):
        self.model = model
        self.client = Groq(api_key=os.environ["GROQ_API_KEY"])
        self.student_info = student_info
    
    def system_message(self):
        try:            
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": get_prompt(self.student_info, "user")
                    }
                ],
                model=self.model,
                max_tokens=int(os.getenv("GROQ_MAX_TOKENS")),
                temperature=1,
                top_p=1,
                stop=None
            )
            return chat_completion
        except Exception as e:
            print(f"Error processing groq: {e}")
            return False