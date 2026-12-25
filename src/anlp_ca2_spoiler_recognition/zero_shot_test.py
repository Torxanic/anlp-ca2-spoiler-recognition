from anlp_ca2_spoiler_recognition.prompts.prompt import Prompt
from anlp_ca2_spoiler_recognition.llm_models.gemini_api import GeminiAPI, Models
from anlp_ca2_spoiler_recognition.data_source.imdb_kaggle_api import IMDBKaggleAPI
from dotenv import load_dotenv
import os

load_dotenv()
task_desc = "You are a Spoiler detection agent. Your task is to read a movie review and do a classification. The review can have spoiler. If you find a spoiler please let me know."

data = IMDBKaggleAPI().download_dataset();

prompt = Prompt(task_description=task_desc, input=data.head(1)["review_text"].values[0])

gemini = GeminiAPI(model_name=Models.GEMINI_3_5_FLASH_LITE)

gemini_response = gemini.call(prompt)

print("Gemini API Response: \n {}".format(gemini_response))


