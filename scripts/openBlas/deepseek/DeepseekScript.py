import os
import time
import csv
import torch
import random
import psutil
from ctypes import cdll
from transformers import AutoTokenizer, AutoModelForCausalLM
from colorama import Fore, Style, init

# Initialize colorama
init(autoreset=True)

# Welcome message
print(Fore.CYAN + Style.BRIGHT + "==============================================")
print(Fore.YELLOW + Style.BRIGHT + "DeepSeek Benchmark Optimized for CPU Inference (float32)")
print(Fore.CYAN + Style.BRIGHT + "==============================================")
print(Fore.GREEN + "Running benchmark... please wait.\n")

# ========== MODEL LOADING ==========

# Let PyTorch use all cores (remove limits now!)
model_name = "deepseek-ai/deepseek-coder-1.3b-base"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).to("cpu")

model = torch.compile(model, backend="inductor")

# Test prompt
input_text = "The fox is on"
tokens = tokenizer(input_text, return_tensors="pt")
input_ids = tokens.input_ids
attention_mask = tokens.attention_mask

# ========== NOW SETTING LIMITS FOR THE BENCHMARK ==========

# Environmental optimizations for OpenMP/OpenBLAS
os.environ["OMP_PROC_BIND"] = "close"
os.environ["OMP_PLACES"] = "cores"
os.environ["GOMP_CPU_AFFINITY"] = "0-63"
os.environ["OMP_SCHEDULE"] = "static"
os.environ["OMP_THREAD_LIMIT"] = "64"

# Global PyTorch settings for benchmark
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)

# Set report folder
report_dir = os.path.expanduser("~/testingLLMs/report/openBlas/deepseek")
os.makedirs(report_dir, exist_ok=True)

# CSV filename with timestamp
timestamp = time.strftime("%Y-%m-%d_%H-%M")
csv_file = os.path.join(report_dir, f"benchmark_openblas_{timestamp}.csv")

# Write header
with open(csv_file, "w", newline="", buffering=1) as file:
    writer = csv.writer(file, delimiter=";")
    writer.writerow(["Tokens Requested", "Cores", "Time (s)", "Output"])

skipped_configs = []

# Start benchmark
for num_tokens in [25]: #range(25, 101, 25):
    print(Fore.BLUE + f"\nTesting {num_tokens} token(s)...")
    for num_threads in [64]: #[1, 2, 4, 8, 16, 24, 32, 48, 64]:
        print(Fore.MAGENTA + f"Running with {num_threads} core(s)...")

        os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
        os.environ["OMP_NUM_THREADS"] = str(num_threads)

        try:
            openblas = cdll.LoadLibrary("libopenblas.so")
            openblas.openblas_set_num_threads(num_threads)
        except OSError:
            print(Fore.RED + "OpenBLAS library not found or could not be loaded.")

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
                do_sample=False,
                use_cache=False
            )

        for _ in range(3):
            torch.manual_seed(random.randint(0, 10000))
            start_time = time.time()
            with torch.no_grad():
                output = model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=num_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                    do_sample=True,
                    use_cache=False
                )
            end_time = time.time()

            tokens_generated = len(output[0]) - len(input_ids[0])
            elapsed_time = end_time - start_time

            if tokens_generated != num_tokens:
                skipped_configs.append((num_tokens, num_threads))
                continue

            output_text = tokenizer.decode(output[0], skip_special_tokens=True).replace("\n", " ")

            with open(csv_file, "a", newline="", buffering=1) as file:
                writer = csv.writer(file, delimiter=';')
                writer.writerow([num_tokens, num_threads, f'{elapsed_time:.4f}'.replace('.', ','), f'"{output_text}"'])

# Final report
if skipped_configs:
    skipped_dir = os.path.join(report_dir, "skipped_configs")
    os.makedirs(skipped_dir, exist_ok=True)
    skipped_log_file = os.path.join(skipped_dir, f"skipped_configs_{timestamp}.log")
    with open(skipped_log_file, "w") as log_file:
        log_file.write("Skipped configurations (requested tokens != generated tokens):\n")
        for tok, cores in skipped_configs:
            log_file.write(f"Tokens requested: {tok}, Cores: {cores}\n")

    print(Fore.RED + "\nThe following configurations were skipped:")
    for tok, cores in skipped_configs:
        print(Fore.RED + f"  - Tokens: {tok}, Cores: {cores}")
    print(Fore.YELLOW + f"\nLog saved in: {skipped_log_file}\n")
else:
    print(Fore.GREEN + "\nAll configurations produced the correct number of tokens.")

print(Fore.GREEN + f"\nFinal report saved in: {csv_file}\n")
