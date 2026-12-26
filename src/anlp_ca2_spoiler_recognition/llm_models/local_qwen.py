import os
from pathlib import Path
import torch
from anlp_ca2_spoiler_recognition.prompts.prompt import Prompt

# Optional: Legt fest, wohin das Modell lokal heruntergeladen/gespeichert wird
# (muss VOR dem Import von transformers passieren)
os.environ["HF_HOME"] = str(Path.cwd() / "hf_cache")

from transformers import AutoModelForCausalLM, AutoTokenizer


class LocalQwen:
    def __init__(self):
        self.model, self.tokenizer, self.device = self.init_model()

    def init_model(self):
        MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

        # 1. Tokenizer laden (wandelt Text in Zahlen/Tokens um)
        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        tokenizer.padding_side = "left"

        # 2. Hardware auswählen (NVIDIA-GPU, Apple Silicon oder CPU)
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

        dtype = torch.float16 if device == "cuda" else torch.float32

        model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            dtype=dtype,
            attn_implementation="eager",
        ).to(device).eval()  # type: ignore

        print("running on", device, f"  {sum(p.numel() for p in model.parameters()):,} parameters")
        return model, tokenizer, device

    def call(self, prompt: str, max_new_tokens: int = 200) -> str:
        messages = [
            {"role": "system", "content": "Du bist ein hilfreicher Assistent."},
            {"role": "user", "content": prompt},
        ]

        # 1. Chat-Format bauen und in Tokens umwandeln
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        # 2. Antwort generieren (no_grad spart VRAM & Zeit)
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # deterministisch (gut für Klassifikation / Tests)
            )

        # 3. Nur die NEU generierten Tokens abschneiden und zurück in Text wandeln
        new_tokens = generated_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


if(__name__ == "__main__"):

    model = LocalQwen()

    print(model.call("Erkläre in einem Satz, was ein Spoiler ist."))
