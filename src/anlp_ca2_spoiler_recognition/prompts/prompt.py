class Prompt:

    def __init__(self, task_description: str = "", input: str = "", position: str = "before"):
        self.task_description = task_description
        self.input = input
        self.examples = []
        self.position = position


    def get_prompt(self) -> str:
        prompt = ""
        if self.position == "before":
            prompt += self.task_description + "\n\n"
        for example in self.examples:
            prompt += f"Input: {example['input']}\nOutput: {example['output']}\n\n"
        if self.position == "after":
            prompt += f"Input: {self.input}\n\n{self.task_description}\nOutput:"
        else:
            prompt += f"Input: {self.input}\nOutput:"
        return prompt

if __name__ == "__main__":
    task_description = "You are a spoiler recognition model. Given a text input, you need to determine whether it contains spoilers or not. Respond with 'Yes' in the first line if it contains spoilers and 'No' if it does not."
    input_text = "In the final episode, the main character dies."
    
    prompt = Prompt(task_description=task_description, input=input_text)
    
    print(prompt.get_prompt())
