import os
import time
import csv
import torch
import random
import psutil
from ctypes import cdll
from transformers import AutoTokenizer, AutoModelForCausalLM
from colorama import Fore, Style, init

# environment optimization OpenMP/OpenBLAS
os.environ["OMP_PROC_BIND"] = "close"
os.environ["OMP_PLACES"] = "cores"
os.environ["GOMP_CPU_AFFINITY"] = "0-63"
os.environ["OMP_SCHEDULE"] = "static"
os.environ["OMP_THREAD_LIMIT"] = "64"

# PyTorch global options 
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)

# colorama (pretty output)
init(autoreset=True)

# Welcome message
print(Fore.CYAN + Style.BRIGHT + "==============================================")
print(Fore.YELLOW + Style.BRIGHT + "GPT-2 Benchmark for CPU (float32)")
print(Fore.CYAN + Style.BRIGHT + "==============================================")
print(Fore.GREEN + "Executing benchmark... please wait.\n")

# report dir TO CHANGE
report_dir = os.path.expanduser("~/report/testing/LLMs/report/gpt-2/openblas")
os.makedirs(report_dir, exist_ok=True)

#  CSV with timestamp
timestamp = time.strftime("%Y-%m-%d_%H-%M")
csv_file = os.path.join(report_dir, f"benchmark_openblas_{timestamp}.csv")

# model and tokenizer upload 
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
with torch.no_grad():
    model = AutoModelForCausalLM.from_pretrained(model_name).to("cpu")

# Prompt
input_text = "The fox is on"
tokens = tokenizer(input_text, return_tensors="pt")
input_ids = tokens.input_ids
attention_mask = tokens.attention_mask

# csv header
with open(csv_file, mode="w", newline="", buffering=1) as file:
    writer = csv.writer(file, delimiter=';')
    writer.writerow(["Tokens Requested", "Cores", "Tokens Generated", "Output", "Time (s)"])

skipped_configs = []

#  token to generate
for num_tokens in range(25, 201, 25):
    print(Fore.BLUE + f"\nTesting {num_tokens} token(s)...")
    for num_threads in [1, 2, 4, 8, 16, 24, 32, 48, 64]:
        print(Fore.MAGENTA + f"Execution with {num_threads} cores...")
        os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
        os.environ["OMP_NUM_THREADS"] = str(num_threads)

        # Set number of threads for OpenBLAS with ctypes
        try:
            openblas = cdll.LoadLibrary("libopenblas.so")
            openblas.openblas_set_num_threads(num_threads)
        except OSError:
            print(Fore.RED + " OpenBlas library not found")

        # Set core affinity
        p = psutil.Process()
        p.cpu_affinity(list(range(num_threads)))
        print(Fore.CYAN + f"CPU Affinity set to: {p.cpu_affinity()}")

        # Warm-up
        with torch.no_grad():
            _ = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=5,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False
            )

        for _ in range(2):  # repetition 
            torch.manual_seed(random.randint(0, 10000))
            start_time = time.time()
            with torch.no_grad():
                output = model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=num_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                    do_sample=True
                )
            end_time = time.time()

            tokens_generated = len(output[0]) - len(input_ids[0])
            elapsed_time = end_time - start_time

            if tokens_generated != num_tokens:
                skipped_configs.append((num_tokens, num_threads))
                continue

            output_text = tokenizer.decode(output[0], skip_special_tokens=True)
            output_text_single_line = output_text.replace("\n", " ")

            with open(csv_file, mode="a", newline="", buffering=1) as file:
                writer = csv.writer(file, delimiter=';')
                writer.writerow([num_tokens, num_threads, round(elapsed_time, 4), f'"{output_text_single_line}"'])
                file.flush()

# Verifica se il file CSV è stato scritto correttamente
if os.path.exists(csv_file) and os.path.getsize(csv_file) > 0:
    print(Fore.GREEN + f"\nBenchmark complete! Data saved in {csv_file}")
    with open(csv_file, mode="r") as file:
        print(Fore.YELLOW + "\nCSV content:")
        print(Fore.WHITE + file.read())
else:
    print(Fore.RED + "Error: CSV file could not be written correctly.\n")

# print and save skipped conf
if skipped_configs:
    # create subdir for skipped conf
    skipped_dir = os.path.join(report_dir, "skipped_configs")
    os.makedirs(skipped_dir, exist_ok=True)

    # file log path
    skipped_log_file = os.path.join(skipped_dir, f"skipped_configs_{timestamp}.log")

    # print file
    with open(skipped_log_file, "w") as log_file:
        log_file.write("Skipped configuration (token requested != token generated):\n")
        for tok, cores in skipped_configs:
            log_file.write(f"Token requested: {tok}, Cores: {cores}\n")

    # print on terminal
    print(Fore.RED + "\n Skipped configuration (token requested != token generated):")
    
    for tok, cores in skipped_configs:
        print(Fore.RED + f"  - Token: {tok}, Cores: {cores}")
    print(Fore.YELLOW + f"\n Log saved in: {skipped_log_file}\n")
else:
    print(Fore.GREEN + "\n token requested == token generated (: ")



