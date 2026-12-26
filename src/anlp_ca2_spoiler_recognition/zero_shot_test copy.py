from anlp_ca2_spoiler_recognition.prompts.prompt import Prompt
from anlp_ca2_spoiler_recognition.nodes.preprocessing import split_data
from anlp_ca2_spoiler_recognition.llm_models.local_qwen import LocalQwen
from dotenv import load_dotenv
from sklearn.metrics import f1_score, confusion_matrix

load_dotenv()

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
    "6_after_yes_no": {
        "position": "after",
        "text": "Does this review contain a spoiler? Answer yes or no.",
        "labels": ("no", "yes"),
    },
    "7_after_alt_labels": {
        "position": "after",
        "text": "Does this review reveal plot details or keep the plot secret? Answer with one word: reveals or secret.",
        "labels": ("secret", "reveals"),
    },
    "8_warning_framing": {
        "position": "after",
        "text": "Should a viewer who has not seen the movie be warned about this review? Answer with one word: warn or ok.",
        "labels": ("ok", "warn"),
    },
    "9_negative_framing": {
        "position": "after",
        "text": "Is this review free of plot spoilers? Answer yes or no.",
        "labels": ("yes", "no"),  # Achtung: hier umgekehrt! yes = safe (0), no = spoiler (1)
    },
    "10_numeric_labels": {
        "position": "after",
        "text": "Classify whether this movie review contains a spoiler. Respond with 1 for spoiler or 0 for no spoiler.",
        "labels": ("0", "1"),
    },
    "11_definition_in_prompt": {
        "position": "after",
        "text": "A spoiler reveals major plot twists, character deaths, or the ending. Does the review above contain a spoiler? Answer with one word: spoiler or safe.",
        "labels": ("safe", "spoiler"),
    },
    "12_true_false": {
        "position": "after",
        "text": "Statement: This movie review contains a spoiler. Is this statement true or false?",
        "labels": ("false", "true"),
    },
    "13_label_order_swapped": {
        "position": "after",
        "text": "Does this review contain a spoiler or not? Answer with one word: safe or spoiler.",
        "labels": ("safe", "spoiler"),
    },
}


def parse_label(response: str, neg_label: str, pos_label: str) -> int | None:
    text = str(response).strip().lower()
    if pos_label in text:
        return 1
    if neg_label in text:
        return 0
    return None


dev, val, test = split_data(50)
model = LocalQwen()

results = []

for name, cfg in PROMPTS.items():
    neg_label, pos_label = cfg["labels"]
    position = cfg.get("position", "before")
    y_true = []
    y_pred = []
    skipped = 0

    for _, row in test.iterrows():
        prompt = Prompt(
            task_description=cfg["text"],
            input=row["review_text"],
            position=position,
        )
        raw_response = model.call(prompt.get_prompt())
        pred = parse_label(raw_response, neg_label, pos_label)

        if pred is None:
            skipped += 1
            continue

        y_true.append(int(row["is_spoiler"]))
        y_pred.append(pred)

    if not y_true:
        print(f"{name}: Keine gültigen Antworten erhalten (übersprungen: {skipped}).")
        continue

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    pred_pos_pct = (sum(y_pred) / len(y_pred)) * 100
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    results.append((name, position, f"{neg_label}, {pos_label}", macro_f1, pred_pos_pct, skipped))

    print(f"\n=== {name} (position={position}) ===")
    print(f"Macro F1: {macro_f1:.3f} | Predicted positive: {pred_pos_pct:.1f}% | Skipped: {skipped}")
    print("Confusion Matrix (Zeilen=True [0,1], Spalten=Pred [0,1]):")
    print(cm)

# Übersichtstabelle wie auf der Folie
print("\n" + "=" * 85)
print(f"{'Prompt':<20} {'Pos':<8} {'Answer words':<18} {'Macro F1':>10} {'Pred pos':>12} {'Skip':>6}")
print("-" * 85)
for name, position, labels_str, macro_f1, pred_pos_pct, skipped in results:
    print(f"{name:<20} {position:<8} {labels_str:<18} {macro_f1:>10.3f} {pred_pos_pct:>11.1f}% {skipped:>6}")
