import torch
import os
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
import datetime
import random

DIR_FOR_CSV_FILE = os.path.expanduser('~/report/testing/LLMs/gpt-2/blis/')
data_ora_corrente = datetime.datetime.now()
nome_file = os.path.join(DIR_FOR_CSV_FILE, data_ora_corrente.strftime("%Y-%m-%dT%H:%M") + ".csv")

# Usa un modello leggero (GPT-2 small)
MODEL_NAME = "gpt2"

# Caricamento del tokenizer e del modello
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# Sposta il modello su CPU
device = torch.device("cpu")
model.to(device)

# Funzione di test
def generate_text(prompt, tokens_to_generate):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    torch.manual_seed(random.randint(0, 10000))
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=tokens_to_generate, pad_token_id=tokenizer.eos_token_id)

    return tokenizer.decode(output[0], skip_special_tokens=True)

# Esegui il test
prompt = "The quick brown fox ran"
with open(nome_file, "w") as f:
    for j in [1, 8, 16, 24, 32, 64]:
        N_CORE = j
        os.environ["BLIS_NUM_THREADS"] = str(N_CORE)
        torch.set_num_threads(N_CORE)
        for i in range(25, 501, 25):
            start_time = time.time()
            answer = generate_text(prompt, i)
            end_time = time.time()
            elapsed_time = end_time - start_time
            output = repr(f"{N_CORE},{i},{elapsed_time},\"{prompt}\",\"{answer}\"")
            print(output)
            f.write(output + "\n")
            f.flush()

