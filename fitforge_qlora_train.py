# ╔══════════════════════════════════════════════════════════════════╗
# ║         FitForge — QLoRA Fine-tuning Script                     ║
# ║         Model  : Llama 3 8B (via Unsloth)                       ║
# ║         Target : Google Colab Free T4 GPU                       ║
# ║         Time   : ~90–120 minutes                                ║
# ║         Dataset: fitforge_training_v2_alpaca.json               ║
# ╚══════════════════════════════════════════════════════════════════╝

# ─────────────────────────────────────────────
# CELL 1 — Install dependencies
# Run this first. Colab will restart kernel once.
# ─────────────────────────────────────────────
# %%capture
# !pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
# !pip install --no-deps "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes
# !pip install datasets evaluate rouge_score


# ─────────────────────────────────────────────
# CELL 2 — Imports
# ─────────────────────────────────────────────
import torch
import json
import os
from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
import evaluate
from collections import defaultdict

print(f"PyTorch version : {torch.__version__}")
print(f"CUDA available  : {torch.cuda.is_available()}")
print(f"GPU             : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
print(f"VRAM            : {round(torch.cuda.get_device_properties(0).total_memory/1e9, 1)} GB" if torch.cuda.is_available() else "")


# ─────────────────────────────────────────────
# CELL 3 — Config (edit these if needed)
# ─────────────────────────────────────────────
CFG = {
    # Model
    "base_model"        : "unsloth/Meta-Llama-3-8B-Instruct-bnb-4bit",  # pre-quantized, loads fast
    "max_seq_length"    : 2048,       # fits T4 16GB VRAM comfortably
    "load_in_4bit"      : True,

    # LoRA
    "lora_r"            : 16,         # rank — 16 is sweet spot for domain adaptation
    "lora_alpha"        : 32,         # typically 2x rank
    "lora_dropout"      : 0.05,
    "target_modules"    : ["q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj"],

    # Training
    "num_epochs"        : 3,          # 3 passes over 1000 examples = 3000 steps at bs=1
    "per_device_batch"  : 2,          # T4 can handle 2 with 2048 seq len
    "grad_accumulation" : 4,          # effective batch = 8
    "warmup_steps"      : 50,
    "learning_rate"     : 2e-4,
    "weight_decay"      : 0.01,
    "lr_scheduler"      : "cosine",
    "optimizer"         : "adamw_8bit",  # 8-bit adam saves ~1GB VRAM

    # Logging / saving
    "logging_steps"     : 10,
    "save_steps"        : 100,
    "output_dir"        : "./fitforge-llama3-qlora",
    "hf_repo"           : "YOUR_HF_USERNAME/fitforge-llama3",  # ← change this

    # Data
    "dataset_path"      : "fitforge_training_v2_alpaca.json",
    "val_split"         : 0.1,        # 10% held out for evaluation
    "seed"              : 42,
}

print("Config loaded ✓")


# ─────────────────────────────────────────────
# CELL 4 — Load base model + apply LoRA
# ─────────────────────────────────────────────
print("\nLoading base model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name      = CFG["base_model"],
    max_seq_length  = CFG["max_seq_length"],
    dtype           = None,           # auto-detect: bf16 on A100, fp16 on T4
    load_in_4bit    = CFG["load_in_4bit"],
)

print("Applying LoRA adapters...")
model = FastLanguageModel.get_peft_model(
    model,
    r               = CFG["lora_r"],
    target_modules  = CFG["target_modules"],
    lora_alpha      = CFG["lora_alpha"],
    lora_dropout    = CFG["lora_dropout"],
    bias            = "none",
    use_gradient_checkpointing = "unsloth",  # 30% less VRAM
    random_state    = CFG["seed"],
    use_rslora      = False,
    loftq_config    = None,
)

# Count trainable parameters
total_params    = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTotal params     : {total_params/1e6:.1f}M")
print(f"Trainable params : {trainable_params/1e6:.2f}M ({100*trainable_params/total_params:.2f}%)")
print("LoRA ready ✓")


# ─────────────────────────────────────────────
# CELL 5 — Set chat template
# ─────────────────────────────────────────────
# Using Llama-3 instruct template (system / user / assistant format)
tokenizer = get_chat_template(
    tokenizer,
    chat_template = "llama-3",
    mapping       = {"role": "role", "content": "content"},
)
print("Chat template applied ✓")


# ─────────────────────────────────────────────
# CELL 6 — Load and format dataset
# ─────────────────────────────────────────────
print(f"\nLoading dataset from: {CFG['dataset_path']}")

with open(CFG["dataset_path"], "r") as f:
    raw_data = json.load(f)

print(f"Raw examples loaded: {len(raw_data)}")

def format_example(example):
    """
    Convert Alpaca format → Llama-3 chat format.

    Input (Alpaca):
        instruction : system prompt
        input       : user message (includes lab values + phase + workout)
        output      : coach response

    Output (Llama-3 ChatML):
        <|begin_of_text|>
        <|start_header_id|>system<|end_header_id|>
        {instruction}
        <|start_header_id|>user<|end_header_id|>
        {input}
        <|start_header_id|>assistant<|end_header_id|>
        {output}
        <|end_of_text|>
    """
    messages = [
        {"role": "system",    "content": example["instruction"]},
        {"role": "user",      "content": example["input"]},
        {"role": "assistant", "content": example["output"]},
    ]
    # apply_chat_template returns the full formatted string
    text = tokenizer.apply_chat_template(
        messages,
        tokenize          = False,
        add_generation_prompt = False,
    )
    return {"text": text}


# Format all examples
formatted = [format_example(ex) for ex in raw_data]
full_dataset = Dataset.from_list(formatted)

# Train / val split
split = full_dataset.train_test_split(
    test_size  = CFG["val_split"],
    seed       = CFG["seed"],
    shuffle    = True,
)
train_dataset = split["train"]
val_dataset   = split["test"]

print(f"Train examples   : {len(train_dataset)}")
print(f"Val examples     : {len(val_dataset)}")
print("\nSample formatted text (first 400 chars):")
print(train_dataset[0]["text"][:400])
print("Dataset ready ✓")


# ─────────────────────────────────────────────
# CELL 7 — Training arguments
# ─────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir                  = CFG["output_dir"],
    num_train_epochs            = CFG["num_epochs"],
    per_device_train_batch_size = CFG["per_device_batch"],
    gradient_accumulation_steps = CFG["grad_accumulation"],
    warmup_steps                = CFG["warmup_steps"],
    learning_rate               = CFG["learning_rate"],
    weight_decay                = CFG["weight_decay"],
    lr_scheduler_type           = CFG["lr_scheduler"],
    optim                       = CFG["optimizer"],
    fp16                        = not torch.cuda.is_bf16_supported(),
    bf16                        = torch.cuda.is_bf16_supported(),
    logging_steps               = CFG["logging_steps"],
    save_steps                  = CFG["save_steps"],
    save_total_limit            = 2,        # keep only last 2 checkpoints (saves disk)
    evaluation_strategy         = "steps",
    eval_steps                  = 100,
    load_best_model_at_end      = True,
    metric_for_best_model       = "eval_loss",
    report_to                   = "none",   # change to "wandb" if you want experiment tracking
    seed                        = CFG["seed"],
)
print("Training args set ✓")


# ─────────────────────────────────────────────
# CELL 8 — Build trainer
# ─────────────────────────────────────────────
trainer = SFTTrainer(
    model           = model,
    tokenizer       = tokenizer,
    train_dataset   = train_dataset,
    eval_dataset    = val_dataset,
    dataset_text_field = "text",
    max_seq_length  = CFG["max_seq_length"],
    dataset_num_proc = 2,
    packing         = True,     # packs short sequences together → ~40% faster training
    args            = training_args,
)

# Show memory usage before training
gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024**3, 1)
max_memory = round(gpu_stats.total_memory / 1024**3, 1)
print(f"GPU memory reserved before training: {start_gpu_memory} GB / {max_memory} GB")
print("Trainer ready ✓")


# ─────────────────────────────────────────────
# CELL 9 — TRAIN
# Estimated time on T4: ~90–120 minutes
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("Starting training...")
print("="*50)

trainer_stats = trainer.train()

# Memory stats after training
used_memory = round(torch.cuda.max_memory_reserved() / 1024**3, 1)
used_memory_lora = round(used_memory - start_gpu_memory, 1)
print(f"\nPeak VRAM used   : {used_memory} GB")
print(f"VRAM for LoRA    : {used_memory_lora} GB")
print(f"Training time    : {round(trainer_stats.metrics['train_runtime']/60, 1)} minutes")
print(f"Train loss       : {round(trainer_stats.metrics['train_loss'], 4)}")
print("Training complete ✓")


# ─────────────────────────────────────────────
# CELL 10 — Evaluate on validation set
# ─────────────────────────────────────────────
print("\nRunning evaluation...")

# Load ROUGE metric
rouge = evaluate.load("rouge")

# Switch model to inference mode
FastLanguageModel.for_inference(model)

def generate_response(user_input, system_prompt=None, max_new_tokens=512):
    """Generate a response from the fine-tuned model."""
    if system_prompt is None:
        system_prompt = (
            "You are Forge, an AI fitness coach specialising in cycle-synced training "
            "for women with vitamin deficiencies. You receive exact blood lab values "
            "(B12 in pg/mL, Vitamin D3 in ng/mL) and menstrual cycle phase. "
            "Interpret clinically, apply cycle phase modifiers, recommend safe workout "
            "modifications, and suggest YouTube channels from the user's saved library."
        )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_input},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize              = True,
        add_generation_prompt = True,
        return_tensors        = "pt",
    ).to("cuda")

    outputs = model.generate(
        input_ids        = inputs,
        max_new_tokens   = max_new_tokens,
        temperature      = 0.7,
        top_p            = 0.9,
        do_sample        = True,
        pad_token_id     = tokenizer.eos_token_id,
    )
    # Decode only the new tokens (not the prompt)
    response = tokenizer.decode(
        outputs[0][inputs.shape[1]:],
        skip_special_tokens = True
    )
    return response

# Run on 50 val examples
print("Evaluating on 50 validation examples...")
val_sample   = val_dataset.select(range(min(50, len(val_dataset))))
predictions  = []
references   = []
safety_correct = 0

for ex in val_sample:
    # Parse original instruction/input from the formatted text
    # (reconstruct from the stored text — we stored full chat format)
    # For eval we use the raw val data instead
    pass

# Simpler: evaluate directly from raw val indices
import random
random.seed(42)
raw_val_indices = list(range(int(len(raw_data) * CFG["val_split"])))
raw_val_sample  = [raw_data[i] for i in random.sample(raw_val_indices, min(50, len(raw_val_indices)))]

safety_tags = ["OK WITH MODS", "NOT RECOMMENDED TODAY", "MEDICAL ATTENTION FIRST"]

for ex in raw_val_sample:
    pred = generate_response(ex["input"], ex["instruction"], max_new_tokens=400)
    predictions.append(pred)
    references.append(ex["output"])

    # Check safety tag accuracy
    expected_tag = next((t for t in safety_tags if t in ex["output"]), None)
    predicted_tag = next((t for t in safety_tags if t in pred), None)
    if expected_tag and expected_tag == predicted_tag:
        safety_correct += 1

# ROUGE scores
rouge_scores = rouge.compute(
    predictions = predictions,
    references  = references,
    use_stemmer = True,
)
safety_accuracy = safety_correct / len(raw_val_sample) * 100

print("\n" + "="*50)
print("EVALUATION RESULTS")
print("="*50)
print(f"ROUGE-1  : {round(rouge_scores['rouge1']*100, 2)}%")
print(f"ROUGE-2  : {round(rouge_scores['rouge2']*100, 2)}%")
print(f"ROUGE-L  : {round(rouge_scores['rougeL']*100, 2)}%")
print(f"Safety tag accuracy : {round(safety_accuracy, 1)}%")
print("(Safety accuracy = % of responses with correct OK/NOT RECOMMENDED/MEDICAL tag)")


# ─────────────────────────────────────────────
# CELL 11 — Quick inference test
# Test the model with a real example
# ─────────────────────────────────────────────
test_queries = [
    # Both deficient, Menstrual phase — should output MEDICAL ATTENTION or NOT RECOMMENDED
    "My B12 is 142 pg/mL and D3 is 11.4 ng/mL. I am in my Menstrual phase, day 2. I was planning HIIT today — is that okay?",

    # Normal B12, insufficient D3, Follicular — should be moderate phase, LISS/Yoga/Pilates
    "Blood results: B12 = 512 pg/mL, Vitamin D = 24.5 ng/mL. I want to do Strength Training. I'm on day 8 of my cycle (Follicular phase).",

    # High B12, sufficient D3, Ovulation — should be PEAK phase, full training encouraged
    "My B12 is 920 pg/mL and D3 is 67 ng/mL. Ovulation phase. Can I do HIIT today?",

    # Toxic D3 — should flag medical review regardless of workout
    "Labs: B12 = 480 pg/mL, D3 = 118 ng/mL. Luteal phase. I want to do Yoga today.",
]

print("\n" + "="*50)
print("INFERENCE TESTS")
print("="*50)
for i, query in enumerate(test_queries, 1):
    print(f"\n── Test {i} ──")
    print(f"Input : {query}")
    response = generate_response(query, max_new_tokens=350)
    print(f"Output: {response[:600]}...")
    print()


# ─────────────────────────────────────────────
# CELL 12 — Save LoRA adapters locally
# This saves only the adapter weights (~80MB)
# NOT the full 8B model (saves Colab disk space)
# ─────────────────────────────────────────────
print("Saving LoRA adapters...")
model.save_pretrained(CFG["output_dir"] + "/lora_adapters")
tokenizer.save_pretrained(CFG["output_dir"] + "/lora_adapters")
print(f"Adapters saved to: {CFG['output_dir']}/lora_adapters ✓")


# ─────────────────────────────────────────────
# CELL 13 — Push to HuggingFace Hub
# Create a free account at huggingface.co first
# Then: huggingface-cli login (run in terminal)
# ─────────────────────────────────────────────
# from huggingface_hub import HfApi
# api = HfApi()
#
# # Option A: Push LoRA adapters only (~80MB — recommended)
# model.push_to_hub(
#     CFG["hf_repo"] + "-lora",
#     token = "YOUR_HF_TOKEN",   # or set HF_TOKEN env var
# )
# tokenizer.push_to_hub(
#     CFG["hf_repo"] + "-lora",
#     token = "YOUR_HF_TOKEN",
# )
# print(f"LoRA adapters pushed to: {CFG['hf_repo']}-lora ✓")
#
# # Option B: Push merged 16-bit model (~16GB — full model, use if serving with vLLM)
# model.save_pretrained_merged(
#     CFG["hf_repo"] + "-merged",
#     tokenizer,
#     save_method = "merged_16bit",
# )
# model.push_to_hub_merged(
#     CFG["hf_repo"] + "-merged",
#     tokenizer,
#     save_method = "merged_16bit",
#     token       = "YOUR_HF_TOKEN",
# )
# print(f"Merged model pushed to: {CFG['hf_repo']}-merged ✓")


# ─────────────────────────────────────────────
# CELL 14 — FastAPI serving endpoint
# Run this AFTER training to serve the model
# Paste into a separate file: serve.py
# Then: uvicorn serve:app --host 0.0.0.0 --port 8000
# ─────────────────────────────────────────────
SERVE_SCRIPT = '''
# serve.py — FitForge inference server
# Install: pip install fastapi uvicorn unsloth
# Run    : uvicorn serve:app --host 0.0.0.0 --port 8000

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
import torch, time

app = FastAPI(title="FitForge AI Coach", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Load model once at startup ──
MODEL_PATH = "./fitforge-llama3-qlora/lora_adapters"
MAX_SEQ    = 2048

print("Loading model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = MODEL_PATH,
    max_seq_length = MAX_SEQ,
    dtype          = None,
    load_in_4bit   = True,
)
FastLanguageModel.for_inference(model)
tokenizer = get_chat_template(tokenizer, chat_template="llama-3")
print("Model ready ✓")

SYSTEM_PROMPT = (
    "You are Forge, an AI fitness coach specialising in cycle-synced training "
    "for women with vitamin deficiencies. You receive exact blood lab values "
    "(B12 in pg/mL, Vitamin D3 in ng/mL) and menstrual cycle phase. "
    "Interpret clinically, apply cycle phase modifiers, recommend safe workout "
    "modifications, and suggest YouTube channels from the user\'s saved library. "
    "Always output a safety tag, training phase, specific guidance, and nutrition advice."
)

# ── Request / Response schemas ──
class CoachRequest(BaseModel):
    message     : str
    b12_value   : float | None = None   # pg/mL — optional, include if user has results
    d3_value    : float | None = None   # ng/mL
    cycle_phase : str   | None = None   # Menstrual/Follicular/Ovulation/Luteal
    saved_channels : list[dict] | None = None  # [{name, url, types}]

class CoachResponse(BaseModel):
    response    : str
    latency_ms  : int

@app.post("/chat", response_model=CoachResponse)
async def chat(req: CoachRequest):
    # Build enriched user message with structured context
    context_parts = [req.message]
    if req.b12_value:
        context_parts.append(f"My B12 is {req.b12_value} pg/mL.")
    if req.d3_value:
        context_parts.append(f"My D3 is {req.d3_value} ng/mL.")
    if req.cycle_phase:
        context_parts.append(f"I am in my {req.cycle_phase} phase.")
    if req.saved_channels:
        ch_summary = ", ".join([f"{c[\'name\']} ({', '.join(c.get(\'types\',[]))})" for c in req.saved_channels[:5]])
        context_parts.append(f"My saved YouTube channels: {ch_summary}.")

    full_message = " ".join(context_parts)

    messages = [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": full_message},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to("cuda")

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            input_ids      = inputs,
            max_new_tokens = 512,
            temperature    = 0.7,
            top_p          = 0.9,
            do_sample      = True,
            pad_token_id   = tokenizer.eos_token_id,
        )
    latency = int((time.time() - t0) * 1000)

    response = tokenizer.decode(
        outputs[0][inputs.shape[1]:],
        skip_special_tokens=True
    )
    return CoachResponse(response=response, latency_ms=latency)

@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_PATH}
'''

with open("serve.py", "w") as f:
    f.write(SERVE_SCRIPT)
print("serve.py written ✓")


# ─────────────────────────────────────────────
# CELL 15 — VRAM estimate summary
# ─────────────────────────────────────────────
print("""
╔══════════════════════════════════════════════════╗
║          VRAM breakdown (T4 16GB)                ║
╠══════════════════════════════════════════════════╣
║  Base model (4-bit)     ~5.0 GB                  ║
║  LoRA adapters          ~0.3 GB                  ║
║  Gradients + optimizer  ~4.5 GB                  ║
║  Activations (bs=2)     ~3.5 GB                  ║
║  Buffer                 ~1.5 GB                  ║
║  ─────────────────────────────                   ║
║  Total estimated        ~14.8 GB / 16 GB ✓       ║
╚══════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════╗
║          Expected training time (T4)             ║
╠══════════════════════════════════════════════════╣
║  900 train examples                              ║
║  3 epochs × 450 steps (packing)                  ║
║  ~10–12 sec/step  →  ~90–120 minutes             ║
╚══════════════════════════════════════════════════╝
""")
