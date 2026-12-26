from anlp_ca2_spoiler_recognition.prompts.prompt import Prompt
from anlp_ca2_spoiler_recognition.llm_models.gemini_api import GeminiAPI, Models
from anlp_ca2_spoiler_recognition.data_source.imdb_kaggle_api import IMDBKaggleAPI
from anlp_ca2_spoiler_recognition.nodes.preprocessing import split_data
from anlp_ca2_spoiler_recognition.llm_models.local_qwen import LocalQwen
from dotenv import load_dotenv

PROMPTS = {
    "1_baseline": {
        "position": "before",
        "text": "Does the following movie review contain a spoiler or not? Answer with one word: spoiler or safe.",
        "labels": ("safe", "spoiler"),
    },
    "2_empty_system": {
        "position": "before",
        "system": "",
        "text": "Does the following movie review contain a spoiler or not? Answer with one word: spoiler or safe.",
        "labels": ("safe", "spoiler"),
    },
    "3_short_wording": {
        "position": "before",
        "text": "Spoiler status of this review (spoiler or safe)?",
        "labels": ("safe", "spoiler"),
    },
    "4_alt_labels": {
        "position": "before",
        "text": "Does this movie review reveal plot details or keep the plot secret? Answer with one word: reveals or secret.",
        "labels": ("secret", "reveals"),
    },
    "5_yes_no": {
        "position": "before",
        "text": "Does the reviewer spoil the movie? Answer yes or no.",
        "labels": ("no", "yes"),
    },
    "6_review_first": {
        "position": "after",
        "text": "Does this review contain a spoiler or not? Answer with one word: spoiler or safe.",
        "labels": ("safe", "spoiler"),
    },
}

load_dotenv()
#task_desc = "You are a Spoiler detection agent. Your task is to read a movie review and do a classification. The review can have spoiler. If you find a spoiler please let me know."
task_desc = "You are a spoiler recognition model. Given a text input, you need to determine whether it contains spoilers or not. Respond with 'Yes' in the first line if it contains spoilers and 'No' if it does not."
dev, test, val = split_data(50)
model = LocalQwen()
for index, row in test.iterrows():
    prompt = Prompt(task_description=task_desc, input=row["review_text"])

    gemini_response = model.call(prompt.get_prompt())
    print("Gemini API Response: \n {}".format(gemini_response))
    print("Expected Label: {}".format(row["is_spoiler"]))
    print("--------------------------------------------------")


