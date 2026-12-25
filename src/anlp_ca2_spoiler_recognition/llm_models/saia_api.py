import os 
from openai import OpenAI
from enum import Enum
from anlp_ca2_spoiler_recognition.prompts.prompt import Prompt

class Models(Enum):
    QWEN_3_6_35B = "qwen3.6-35b-a3b" # ausschalbares reasoning
    QWEN_3_5_397B = "qwen3.5-397b-a17b" #starkes Modell konkurenz zu helium
    LLAMA_3_1_8B = "meta-llama-3.1-8b-instruct" # Einfaches Modell ohne Reasoning, aber mit guter Performance

class SaiaApi:
    def __init__(self, model: Models = Models.QWEN_3_6_35B):
        self.model = model
        self.client = OpenAI( 
          api_key=os.getenv("SAIA_API_KEY"), 
          base_url="https://chat-ai.academiccloud.de/v1", 
          ) 

    def call(self, prompt: Prompt) -> str:
        response = self.client.chat.completions.create(
            model=self.model.value,
            messages=[
                {"role": "system", "content": "Du bist ein hilfreicher Assistent."},
                {"role": "user", "content": prompt.get_prompt()}
            ]
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError(f"Empty response from model {self.model.value}")
        return content


    def list_models(self):
        models = self.client.models.list() 
        return sorted(models.data, key=lambda x: x.id)

