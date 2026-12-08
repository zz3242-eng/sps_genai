"""
Module 9 Class Activity: fine-tune a small GPT-2 (openai-community/gpt2) for
question-answering on a subset of the Nectar dataset (berkeley-nest/Nectar).

For each Nectar row we take the `prompt` and its rank==1.0 (best) `answer` to
build a QA pair. The prompt tokens are masked out of the loss (label = -100)
so the model is trained to generate the answer, not to reproduce the prompt.

Saves the fine-tuned model + tokenizer to ./llm_qa_model/, loaded by
app/llm_model.py for the /generate_with_llm endpoint.
"""

import random

import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

SEED = 42
MAX_LENGTH = 64
MAX_SCAN = 25000
N_TRAIN = 300
N_TEST = 30
MODEL_NAME = "openai-community/gpt2"
OUTPUT_DIR = "llm_qa_model"

random.seed(SEED)
torch.manual_seed(SEED)



def collect_candidates(tokenizer):
    raw = load_dataset("berkeley-nest/Nectar", split="train")
    candidates = []
    for i, ex in enumerate(raw):
        if i >= MAX_SCAN:
            break
        if not ex.get("good_natured", True):
            continue
        prompt = ex["prompt"]
        if "Human:" not in prompt:
            continue
        answer = next((a["answer"] for a in ex["answers"] if a.get("rank") == 1.0), None)
        if not answer:
            continue
        n_tokens = len(tokenizer.encode(prompt + answer))
        if n_tokens <= MAX_LENGTH:
            candidates.append({"prompt": prompt, "answer": answer.strip()})
    random.shuffle(candidates)
    return candidates


def build_tokenize_fn(tokenizer):
    def tokenize_fn(example):
        prompt_ids = tokenizer.encode(example["prompt"])
        full_text = example["prompt"] + example["answer"] + tokenizer.eos_token
        encoded = tokenizer(
            full_text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )
        labels = list(encoded["input_ids"])
        prompt_len = min(len(prompt_ids), MAX_LENGTH)
        for i in range(prompt_len):
            labels[i] = -100
        for i, mask in enumerate(encoded["attention_mask"]):
            if mask == 0:
                labels[i] = -100
        encoded["labels"] = labels
        return encoded

    return tokenize_fn


def main():
    # MPS ran out of GPU memory on this machine and crashed mid-training, so we
    # train on CPU instead (slower per step, but stable and doesn't stall the rest
    # of the machine).
    device = torch.device("cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    print("Scanning Nectar for short QA candidates...")
    candidates = collect_candidates(tokenizer)
    print(f"Found {len(candidates)} candidates <= {MAX_LENGTH} tokens")

    n_train = min(N_TRAIN, max(0, len(candidates) - N_TEST))
    train_rows = candidates[:n_train]
    test_rows = candidates[n_train:n_train + N_TEST]
    print(f"Using {len(train_rows)} train / {len(test_rows)} test examples")

    train_ds = Dataset.from_list(train_rows)
    test_ds = Dataset.from_list(test_rows)

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)

    tokenize_fn = build_tokenize_fn(tokenizer)
    train_tok = train_ds.map(tokenize_fn, remove_columns=["prompt", "answer"])
    test_tok = test_ds.map(tokenize_fn, remove_columns=["prompt", "answer"])

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir="./_llm_train_tmp",
        num_train_epochs=2,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        learning_rate=5e-5,
        logging_steps=50,
        eval_strategy="no",
        save_strategy="no",
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=test_tok,
        data_collator=data_collator,
    )

    trainer.train()

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved fine-tuned QA model to ./{OUTPUT_DIR}/")

    # quick sanity check
    model.eval()
    sample_prompt = "\n\nHuman: What is the capital of France?\n\nAssistant: "
    inputs = tokenizer(sample_prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=40, pad_token_id=tokenizer.eos_token_id)
    print("Sample generation:", tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
