# ============================================================
# finetune.py — Phase 5: Fine-Tune Kalash AI on Your Dataset
#
# Uses LoRA (Low-Rank Adaptation) — a technique that fine-tunes
# only a tiny fraction of model parameters, making it possible
# to train on a free Google Colab GPU.
#
# REQUIREMENTS:
#   pip install transformers peft datasets accelerate bitsandbytes
#
# HOW TO USE:
#   1. First run teacher_ai.py to generate data/dataset.jsonl
#   2. Run: python finetune.py
#   3. Trained model saved to models/kalash-finetuned
#   4. Load the model in Ollama (see README for instructions)
#
# RECOMMENDED: Run this on Google Colab (free T4 GPU) — not on
# your local machine unless you have 8GB+ VRAM.
# ============================================================

import json
import os
from config import CONFIG


def load_dataset():
    """Load the JSONL dataset into a list of dicts."""
    path = CONFIG["dataset_file"]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Run teacher_ai.py first to generate training data."
        )
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    print(f"Loaded {len(data)} training examples.")
    return data


def format_prompt(example: dict) -> str:
    """Convert a dataset entry to the instruction-tuning prompt format."""
    instruction = example["instruction"]
    response = example["output"]
    return (
        f"### Instruction:\n{instruction}\n\n"
        f"### Response:\n{response}\n"
    )


def run_finetuning():
    """Main fine-tuning function using LoRA + HuggingFace."""
    try:
        import torch
        from transformers import (
            AutoTokenizer, AutoModelForCausalLM,
            TrainingArguments, Trainer, DataCollatorForSeq2Seq
        )
        from peft import LoraConfig, get_peft_model, TaskType
        from datasets import Dataset
    except ImportError:
        print("Missing packages. Run:")
        print("pip install transformers peft datasets accelerate bitsandbytes torch")
        return

    print("\n" + "="*55)
    print("  Kalash AI — LoRA Fine-Tuning")
    print("="*55)

    # Load data
    raw_data = load_dataset()
    if len(raw_data) < 10:
        print("Warning: Dataset is very small (<10 examples). Add more questions in teacher_ai.py")

    # Format prompts
    formatted = [{"text": format_prompt(ex)} for ex in raw_data]
    dataset = Dataset.from_list(formatted)
    dataset = dataset.train_test_split(test_size=0.1)

    print(f"Training: {len(dataset['train'])} | Validation: {len(dataset['test'])}")

    # Load base model and tokenizer
    model_name = CONFIG["base_model"]
    print(f"\nLoading base model: {model_name}")
    print("(This may take a few minutes on first run — downloading ~600MB)")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )

    # Apply LoRA — only train a tiny subset of weights
    print("\nApplying LoRA configuration...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=CONFIG["lora_r"],
        lora_alpha=CONFIG["lora_alpha"],
        target_modules=["q_proj", "v_proj"],  # Which layers to adapt
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # Shows how few params are being trained!

    # Tokenize dataset
    def tokenize(example):
        result = tokenizer(
            example["text"],
            truncation=True,
            max_length=512,
            padding="max_length"
        )
        result["labels"] = result["input_ids"].copy()
        return result

    tokenized = dataset.map(tokenize, batched=True)

    # Training configuration
    output_dir = CONFIG["finetune_output"]
    os.makedirs(output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=CONFIG["train_epochs"],
        per_device_train_batch_size=CONFIG["train_batch"],
        gradient_accumulation_steps=4,
        learning_rate=CONFIG["learning_rate"],
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        save_steps=50,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding=True),
    )

    # Train!
    print("\nStarting training...")
    trainer.train()

    # Save
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nModel saved to: {output_dir}")
    print("\nNext step: Use this model with the transformers library or")
    print("convert it to GGUF format to use with Ollama.")
    print("See README.md → 'Using Your Fine-Tuned Model' section.")


if __name__ == "__main__":
    run_finetuning()
