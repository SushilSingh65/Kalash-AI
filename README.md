# Kalash AI — Your Personal AI Assistant Built From Scratch

> A modular, locally-running AI assistant that learns from multiple AI teachers,
> answers from your documents, runs tools, and can be fine-tuned into your own model.

---

## What Is Kalash AI?

Kalash AI is a step-by-step AI project that starts as a simple local chatbot and
grows into a full AI system with:

- Local LLM chat (no internet, no API cost)
- Persistent memory (remembers you between sessions)
- RAG — answers from your own documents (PDF, TXT, MD)
- Tools — calculator, code runner, web search
- Web UI (browser-based chat interface)
- Multi-teacher learning (learns from GPT, Gemini, etc.)
- Fine-tuning on collected data (LoRA/QLoRA)

---

## Quick Start (5 minutes)

### Step 1 — Prerequisites

Make sure you have:
- Python 3.10 or newer: https://python.org
- Ollama installed: https://ollama.com

### Step 2 — Install Ollama and download a model

```bash
# After installing Ollama, open a terminal and run:
ollama pull mistral       # Recommended (needs 8GB RAM)
# OR
ollama pull tinyllama     # Lightweight (needs 4GB RAM)
# OR
ollama pull llama3        # Most powerful (needs 16GB RAM)
```

### Step 3 — Install Python packages

```bash
cd kalash_ai
pip install -r requirements.txt
```

> If you get errors on bitsandbytes, that's fine — it's only needed for GPU fine-tuning.
> Just install the core packages:
> `pip install requests chromadb sentence-transformers pymupdf streamlit duckduckgo-search`

### Step 4 — Start Ollama (keep this running in background)

```bash
ollama serve
```

### Step 5 — Run Kalash AI!

**Option A: Terminal chatbot**
```bash
python main.py
```

**Option B: Web browser UI**
```bash
streamlit run ui/app.py
```
Then open http://localhost:8501 in your browser.

---

## Project Structure

```
kalash_ai/
├── main.py              ← Terminal chatbot (start here)
├── config.py            ← All settings (model, API keys, etc.)
├── memory.py            ← Persistent chat history
├── llm_client.py        ← Talks to Ollama
├── rag_engine.py        ← Document search (RAG)
├── teacher_ai.py        ← Multi-teacher dataset generator
├── finetune.py          ← LoRA fine-tuning script
├── utils.py             ← Helper functions
│
├── tools/
│   └── tool_manager.py  ← Calculator, code runner, web search
│
├── ui/
│   └── app.py           ← Streamlit web interface
│
├── data/
│   └── documents/       ← PUT YOUR DOCUMENTS HERE (PDF, TXT, MD)
│
├── memory/
│   └── memory.json      ← Auto-created chat history
│
├── vectorstore/         ← Auto-created ChromaDB index
├── logs/                ← Saved conversations
└── models/              ← Fine-tuned model output (Phase 5)
```

---

## How to Add Your Own Documents

1. Put any `.txt`, `.pdf`, or `.md` file in `data/documents/`
2. Restart Kalash AI (or type `reload docs` in the chat)
3. Ask questions about your documents!

Example: If you put your physics notes as `data/documents/physics.pdf`, you can ask:
```
You: What does my physics notes say about Newton's laws?
Kalash AI: According to [Source: physics.pdf], Newton's first law states...
```

---

## CLI Commands

| Command | What it does |
|---------|--------------|
| `history` | Show conversation history |
| `clear` | Wipe memory |
| `reload docs` | Re-index documents |
| `doc count` | Show number of indexed chunks |
| `tools` | List available tools |
| `save` | Save conversation to logs/ |
| `quit` | Exit |

---

## Tool Usage Examples

Kalash AI auto-detects when you need a tool:

```
You: calculate 15% of 2500
[Tool: calculator] Calculator result: 15/100 * 2500 = 375.0

You: search for latest news about AI in 2025
[Tool: web_search] Web search results: ...

You: run this code:
```python
for i in range(5):
    print(i * i)
```
[Tool: run_code] Code output:
0, 1, 4, 9, 16
```

---

## Phase 4: Multi-Teacher Dataset Generation

This is how Kalash AI learns from other AI models.

### Setup

Add your API keys in `config.py`:
```python
"teacher_apis": {
    "openai": "sk-...",      # From platform.openai.com
    "gemini": "AIza...",     # From aistudio.google.com
}
```

### Run the generator

```bash
python teacher_ai.py
```

This will:
1. Send questions to Ollama (local), GPT, and Gemini
2. Compare the answers
3. Save the best answers to `data/dataset.jsonl`

### Add more questions

Open `teacher_ai.py` and add questions to `QUESTION_BANK`:
```python
QUESTION_BANK = {
    "your_topic": [
        "Your question 1?",
        "Your question 2?",
    ],
    ...
}
```

---

## Phase 5: Fine-Tuning (Recommended: Google Colab)

### On Google Colab (FREE T4 GPU)

1. Go to https://colab.research.google.com
2. Upload your `kalash_ai/` folder
3. Run:
```python
!pip install transformers peft datasets accelerate bitsandbytes torch
!python finetune.py
```

### On your local machine (needs GPU)

```bash
pip install torch transformers peft datasets accelerate bitsandbytes
python finetune.py
```

### Using your fine-tuned model

After training, the model is saved to `models/kalash-finetuned/`.

To use it with Ollama:
1. Convert to GGUF format (see: https://github.com/ggerganov/llama.cpp)
2. Create a Modelfile:
   ```
   FROM ./kalash-finetuned.gguf
   ```
3. Run: `ollama create kalash-v1 -f Modelfile`
4. Update `config.py`: `"model_name": "kalash-v1"`

---

## Changing the AI Model

Edit `config.py`:
```python
"model_name": "mistral"    # Default
"model_name": "llama3"     # More powerful
"model_name": "tinyllama"  # Fastest, least RAM
"model_name": "codellama"  # Best for coding
```

Then make sure you've pulled it: `ollama pull <model_name>`

---

## Roadmap

| Phase | Feature | Status |
|-------|---------|--------|
| 1 | Local chatbot + CLI | ✅ Done |
| 2 | Persistent memory + RAG | ✅ Done |
| 3 | Tools + Web UI | ✅ Done |
| 4 | Multi-teacher dataset generation | ✅ Done |
| 5 | LoRA fine-tuning | ✅ Done |
| 6 | Deploy to cloud (HuggingFace Spaces) | 🔜 Next |
| 7 | RLHF feedback loop | 🔜 Future |
| 8 | Multi-modal (images) | 🔜 Future |

---

## Troubleshooting

**"Ollama is not running"**
→ Open a terminal and run: `ollama serve`

**"Module not found"**
→ Run: `pip install -r requirements.txt`

**Slow responses**
→ Switch to a smaller model in config.py: `"model_name": "tinyllama"`

**ChromaDB errors on first run**
→ Delete the `vectorstore/` folder and restart

**Out of memory**
→ Use `tinyllama` model, close other apps

---

## Credits

Built with:
- Ollama — https://ollama.com
- ChromaDB — https://www.trychroma.com
- Sentence Transformers — https://sbert.net
- Streamlit — https://streamlit.io
- HuggingFace PEFT — https://github.com/huggingface/peft

---

*Kalash AI — From zero to your own AI system, one phase at a time.*
