"""
Assignment 5, Part 1: RL post-training (REINFORCE, as in the Module 11 notebook)
so the Module 9 QA model (./llm_qa_model/) answers starting with
"Great question!" and ending with "Let me know more!". Short, common phrases
are used so that random sampling can actually stumble onto partial matches
and generate a usable reward signal. Saves the result to ./llm_rl_model/.
"""

import random
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_DIR, OUTPUT_DIR = "llm_qa_model", "llm_rl_model"
MAX_NEW_TOKENS, EPISODES_PER_UPDATE, NUM_UPDATES, LEARNING_RATE = 38, 4, 150, 2e-5
REQUIRED_START = "Great question!"
REQUIRED_END = "Let me know more!"
QUESTIONS = [
    "What is the capital of France?", "How do airplanes fly?", "What causes rain?",
    "Why is the sky blue?", "How does a computer work?", "What is photosynthesis?",
    "Why do we need sleep?", "What is machine learning?", "How do vaccines work?",
    "What is the speed of light?", "Why do seasons change?", "What is an algorithm?",
    "How does the internet work?", "What is gravity?", "Why is the ocean salty?",
    "What is DNA?", "How do plants grow?", "What is climate change?",
    "Why do we dream?", "What is inflation?",
]

random.seed(42)
torch.manual_seed(42)


def format_prompt(question):
    return f"\n\nHuman: {question}\n\nAssistant: "


def match_score(text, target, from_end):
    t, g = text.lower(), target.lower()
    if from_end:
        t, g = t[::-1], g[::-1]
    n = 0
    for a, b in zip(t, g):
        if a != b:
            break
        n += 1
    return n / len(g)


def compute_reward(answer):
    answer = answer.strip()
    return 5.0 * match_score(answer, REQUIRED_START, False) + 5.0 * match_score(answer, REQUIRED_END, True)


def run_episode(model, tokenizer, device):
    prompt = format_prompt(random.choice(QUESTIONS))
    prompt_ids = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = prompt_ids["input_ids"].shape[1]

    model.eval()
    with torch.no_grad():
        full_ids = model.generate(**prompt_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                                   temperature=1.0, top_p=0.95, no_repeat_ngram_size=4,
                                   pad_token_id=tokenizer.eos_token_id)[0]

    answer_text = tokenizer.decode(full_ids[prompt_len:], skip_special_tokens=True)
    reward = compute_reward(answer_text)

    # Re-score the generated sequence with gradients enabled (teacher forcing) to get
    # d(log P(generated tokens)) / d(theta) for the policy-gradient step.
    model.train()
    sequence = full_ids.unsqueeze(0)
    logits = model(sequence).logits[:, :-1, :]
    targets = sequence[:, 1:]
    token_log_probs = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    answer_log_prob = token_log_probs[0, prompt_len - 1:].mean()

    return answer_log_prob, reward


WARM_START_EXAMPLES = [
    ("What is the capital of France?", "Here is some helpful information to consider."),
    ("How do airplanes fly?", "This is an interesting topic worth exploring further."),
    ("What causes rain?", "Let me share what I know about this."),
    ("Why is the sky blue?", "There are several factors that matter here."),
    ("What is machine learning?", "I will do my best to explain this clearly."),
    ("What is DNA?", "Here is a short overview to get you started."),
    ("How does the internet work?", "This is a broad topic with a few key points."),
    ("What is gravity?", "Let me walk you through the basics."),
]


def warm_start(model, tokenizer, device, epochs=1, lr=3e-5):
    """A few light supervised steps so the model has *some* (not guaranteed)
    probability of the target wrapper, giving REINFORCE a reward signal to
    work with. It still has to learn to produce the format reliably on its own."""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for question, filler in WARM_START_EXAMPLES:
            # Tokenize the prompt and the completion separately, then concatenate
            # token ids (not strings) so the prompt's trailing-space token matches
            # exactly what generate() sees in run_episode. Joining as one string
            # and re-tokenizing lets GPT-2's BPE fuse that space into the next
            # word as a different token, teaching the model a context it never
            # actually sees at generation time.
            prompt_ids = tokenizer(format_prompt(question))["input_ids"]
            completion_ids = tokenizer(f"{REQUIRED_START} {filler} {REQUIRED_END}{tokenizer.eos_token}")["input_ids"]
            input_ids = torch.tensor([prompt_ids + completion_ids]).to(device)
            labels = input_ids.clone()
            labels[0, :len(prompt_ids)] = -100

            optimizer.zero_grad()
            model(input_ids=input_ids, labels=labels).loss.backward()
            optimizer.step()
    print("Warm-start done.")


def main():
    device = torch.device("cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_DIR).to(device)
    warm_start(model, tokenizer, device, epochs=3)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for update in range(NUM_UPDATES):
        optimizer.zero_grad()
        results = [run_episode(model, tokenizer, device) for _ in range(EPISODES_PER_UPDATE)]
        log_probs, rewards = zip(*results)

        # Baseline = batch-mean reward, subtracted from each episode's reward (the
        # "advantage"). This reduces gradient variance: a batch where every episode
        # scores about the same gives little useful signal and should not force a
        # large update.
        baseline = sum(rewards) / len(rewards)
        loss = torch.stack([-lp * (r - baseline) for lp, r in zip(log_probs, rewards)]).mean()
        loss.backward()
        optimizer.step()

        if update % 5 == 0 or update == NUM_UPDATES - 1:
            print(f"update {update:3d}  avg_reward={sum(rewards) / len(rewards):.2f}  loss={loss.item():.3f}")

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved RL post-trained model to ./{OUTPUT_DIR}/")

    # quick sanity check
    model.eval()
    for q in ["What is the capital of France?", "How do airplanes fly?"]:
        prompt = format_prompt(q)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                              temperature=0.8, top_p=0.9, no_repeat_ngram_size=4,
                              pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        print("Q:", q, "\nA:", text[len(prompt):], "\n---")


if __name__ == "__main__":
    main()
