import os
import time
import torch
import datetime
import random
import csv
from transformers import AutoModelForCausalLM, AutoTokenizer

# === Configurazione ===
MODEL_NAME = "gpt2"
OUTPUT_DIR = os.path.expanduser("~/report/testing/LLMs/gpt-2/blis/")
TOKENS_TO_GENERATE = 25
PROMPT = ("The fox ran off")

# === Funzioni ===

def generate_text(prompt: str, tokens_to_generate: int, model, tokenizer, device) -> str:
    """
    Genera del testo a partire da un prompt utilizzando un modello di linguaggio causale.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    torch.manual_seed(random.randint(0, 10000))
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=tokens_to_generate,
            pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(output[0], skip_special_tokens=True)


def ensure_directory_exists(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def main():
    # Prepara directory e file CSV
    ensure_directory_exists(OUTPUT_DIR)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M")
    csv_path = os.path.join(OUTPUT_DIR, f"{timestamp}.csv")

    # Carica modello e tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    device = torch.device("cpu")
    model.to(device)

    # Scrive risultati in formato CSV
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["num_threads", "tokens_generated", "iteration", "elapsed_time_sec", "prompt", "output_text"])

        for num_threads in [1, 8, 16, 24, 32, 64]:
            os.environ["BLIS_NUM_THREADS"] = str(num_threads)
            torch.set_num_threads(num_threads)

            start_time = time.time()
            output_text = generate_text(PROMPT, TOKENS_TO_GENERATE, model, tokenizer, device)
            elapsed_time = time.time() - start_time

            writer.writerow([
                num_threads,
                TOKENS_TO_GENERATE,
                0,
                round(elapsed_time, 6),
                PROMPT,
                output_text
            ])
            print(f"Threads: {num_threads}, Time: {elapsed_time:.4f}s")

if __name__ == "__main__":
    main()

