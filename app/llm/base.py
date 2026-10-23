import logging
import os
from openai import OpenAI
from app.llm.prompts import get_prompt, get_system_prompt

logger = logging.getLogger(__name__)


class Llm:
    def __init__(self, model, task, **data):
        """
        Initialize Llm.

        Args:
            model: dict with model name and base URL
            task: name of the task
            **data: data to be passed to the Llm instance
        """
        self.model = model.get("model", "qwen2.5-3b-instruct")
        self.base_url = model.get("base_url", "http://localhost:8000/v1")
        self.task = task
        self.data = data
        try:
            self.client = OpenAI(base_url=self.base_url, api_key=model.get("api_key", "not-needed"))
            logger.debug(f"Initialized LLM client for task '{task}', model '{self.model}' at '{self.base_url}'")
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client for {self.base_url}: {e}", exc_info=True)
            self.client = None

    def system_message(self):
        """
        Creates a system message for the given task and requests completion.

        Returns:
            ChatCompletion | None: Completion response from LLM server, or None on failure.
        """
        if self.client is None:
            logger.error(f"Cannot send request: LLM client is not initialized for {self.base_url}")
            return None

        try:
            system_prompt = get_system_prompt(self.task)
            user_prompt = get_prompt(self.task, **self.data)
        except Exception as e:
            logger.error(f"Failed to prepare prompts for task '{self.task}': {e}", exc_info=True)
            return None

        try:
            max_tokens = int(os.getenv("MAX_TOKENS", "300"))
            logger.debug(f"Sending chat completion request for task '{self.task}' to model '{self.model}'")
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                model=self.model,
                max_tokens=max_tokens,
                temperature=0.1,
                top_p=1,
                stop=None,
            )
            return chat_completion
        except Exception as e:
            logger.error(f"Error communicating with LLM server at {self.base_url}: {e}")
            return None
