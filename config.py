# ============================================================
# config.py — Kalash AI Central Configuration
# All settings live here. Change values here to customize.
# ============================================================

CONFIG = {
    # ── LLM (Ollama local model) ─────────────────────────────
    "model_name":    "mistral",        # or "llama3", "tinyllama"
    "ollama_url":    "http://localhost:11434/api/chat",
    "temperature":   0.7,
    "max_history":   10,
    "system_prompt": (
        "You are Kalash AI, a powerful, honest, and helpful AI assistant. "
        "You are knowledgeable across all domains: coding, science, math, "
        "general knowledge, reasoning, and creative tasks. "
        "When document context is provided, use it to answer accurately and "
        "cite the source. When tools produce results, incorporate them clearly. "
        "Always be concise but thorough."
    ),

    # ── Persistent memory ────────────────────────────────────
    "memory_file":   "memory/memory.json",

    # ── RAG (document search) ────────────────────────────────
    "docs_folder":       "data/documents",
    "vectorstore_path":  "vectorstore",
    "embedding_model":   "all-MiniLM-L6-v2",
    "chunk_size":        500,
    "chunk_overlap":     50,
    "top_k_results":     3,

    # ── Multi-teacher AI (Phase 4) ───────────────────────────
    # Add your API keys here when ready. Leave empty to skip.
    "teacher_apis": {
        "openai":    "",   # your OpenAI API key
        "gemini":    "",   # your Google Gemini API key
        # Claude (Anthropic) key goes here too if you get one
    },

    # ── Dataset generation (Phase 4) ────────────────────────
    "dataset_file":  "data/dataset.jsonl",

    # ── Fine-tuning (Phase 5) ────────────────────────────────
    "base_model":    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "finetune_output": "models/kalash-finetuned",
    "lora_r":        8,
    "lora_alpha":    16,
    "train_epochs":  3,
    "train_batch":   4,
    "learning_rate": 2e-4,
}
