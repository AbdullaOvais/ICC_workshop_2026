#!/usr/bin/env python3
import os
import argparse
import time
import psutil
import torch
import resource
from transformers import AutoTokenizer, AutoModelForCausalLM, logging

# ------------------------------
# Disable HF warnings & tqdm
# ------------------------------
logging.set_verbosity_error()           # hide warnings
os.environ["TQDM_DISABLE"] = "1"       # disable tqdm monitor

# ------------------------------
# Arguments
# ------------------------------
parser = argparse.ArgumentParser(description="Edge LLM Inference (low RAM)")
parser.add_argument("--model", type=str, default="distilgpt2", help="HuggingFace model name or local folder")
parser.add_argument("--prompt", type=str, default="Hello AI, can you summarize this sentence?", help="Prompt text")
parser.add_argument("--max_tokens", type=int, default=50, help="Max new tokens")
parser.add_argument("--cores", type=int, default=2, help="CPU cores to use")
parser.add_argument("--memory", type=float, default=3.0, help="Max RAM in GB")
args = parser.parse_args()

# ------------------------------
# CPU pinning & threads
# ------------------------------
torch.set_num_threads(args.cores)
process = psutil.Process(os.getpid())
if hasattr(os, "sched_setaffinity"):  # Linux only
    os.sched_setaffinity(0, set(range(args.cores)))

# ------------------------------
# Soft memory limit
# ------------------------------
soft_limit_bytes = int(args.memory * 1024 ** 3)
try:
    resource.setrlimit(resource.RLIMIT_AS, (soft_limit_bytes, soft_limit_bytes))
except:
    pass  # Windows or unsupported

# ------------------------------
# Load tokenizer & model
# ------------------------------
print(f"Loading model '{args.model}' ...")
tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=False)
model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=False)

# Fix pad token issue for GPT-style models
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model.eval()
device = torch.device("cpu")
model.to(device)

# ------------------------------
# Prepare input
# ------------------------------
inputs = tokenizer(args.prompt, return_tensors="pt", padding=True)
input_ids = inputs["input_ids"].to(device)
attention_mask = inputs["attention_mask"].to(device)

# ------------------------------
# Run inference & track resources
# ------------------------------
start_time = time.time()
with torch.no_grad():
    output_ids = model.generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=args.max_tokens,
        pad_token_id=tokenizer.pad_token_id
    )
end_time = time.time()

output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

# CPU and memory usage
cpu_percent = process.cpu_percent(interval=0.1)
mem_mb = process.memory_info().rss / (1024 ** 2)

# ------------------------------
# Display results
# ------------------------------
print("\nGenerated Text:\n")
print(output_text)
print("\n--- Edge Inference Stats ---")
print(f"CPU Usage: {cpu_percent:.2f}% (max {args.cores*100:.0f}%)")
print(f"Memory Usage: {mem_mb:.2f} MB")
print(f"Inference Time: {(end_time-start_time)*1000:.2f} ms")
