from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "llm_qa_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
model.eval()


def generate_with_llm(question, length):
    prompt = f"\n\nHuman: {question}\n\nAssistant: "
    inputs = tokenizer(prompt, return_tensors="pt")
    output = model.generate(
        **inputs,
        max_new_tokens=length,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        repetition_penalty=1.3,
        no_repeat_ngram_size=3,
    )
    generated = tokenizer.decode(output[0], skip_special_tokens=True)
    return generated[len(prompt):].strip()
