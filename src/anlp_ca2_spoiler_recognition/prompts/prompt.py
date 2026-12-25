class Prompt:

    def __init__(self, task_description: str = "", input: str = ""):
        self.task_description = task_description
        self.input = input
        self.examples = []


    def get_prompt(self) -> str:
        prompt = self.task_description + "\n\n"
        for example in self.examples:
            prompt += f"Input: {example['input']}\nOutput: {example['output']}\n\n"
        prompt += f"Input: {self.input}\nOutput:"
        return prompt

if __name__ == "__main__":
    task_description = "You are a spoiler recognition model. Given a text input, you need to determine whether it contains spoilers or not. Respond with 'Yes' if it contains spoilers and 'No' if it does not."
    input_text = "In the final episode, the main character dies."
    
    prompt = Prompt(task_description=task_description, input=input_text)
    
    print(prompt.get_prompt())
