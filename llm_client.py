# ============================================================
# llm_client.py — Talks to Ollama, injects RAG + tool results
# ============================================================

import requests
from config import CONFIG


def get_response(memory, rag_engine=None, tool_result=None,
                 system_prompt=None) -> str:
    """
    Build the full prompt and send to Ollama.

    Parameters:
        memory      — Memory object (chat history)
        rag_engine  — RAGEngine object (optional, for document search)
        tool_result — String output from a tool run (optional)
        system_prompt — Override the default system prompt
    """
    messages = []
    full_system = system_prompt or CONFIG["system_prompt"]

    # Inject RAG context if available
    if rag_engine:
        history = memory.get_history()
        last_user = next(
            (m["content"] for m in reversed(history) if m["role"] == "user"), ""
        )
        if last_user:
            context = rag_engine.search(last_user)
            if context:
                full_system += (
                    "\n\nRelevant document context:\n"
                    "════════════════════════════\n"
                    f"{context}\n"
                    "════════════════════════════\n"
                    "Use the above context where relevant. Always mention the source."
                )

    # Inject tool result if available
    if tool_result:
        full_system += (
            f"\n\nA tool was just run and produced this result:\n"
            f"════════════════════════════\n"
            f"{tool_result}\n"
            f"════════════════════════════\n"
            "Incorporate this result naturally in your response."
        )

    messages.append({"role": "system", "content": full_system})
    messages.extend(memory.get_history())

    payload = {
        "model":   CONFIG["model_name"],
        "messages": messages,
        "stream":  False,
        "options": {"temperature": CONFIG["temperature"]}
    }

    try:
        resp = requests.post(CONFIG["ollama_url"], json=payload, timeout=180)
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        return ("❌ Ollama is not running.\n"
                "Start it with: ollama serve\n"
                "Then in another terminal: ollama pull mistral")
    except requests.exceptions.Timeout:
        return "❌ Model timed out. Try a smaller model (tinyllama) in config.py."
    except Exception as e:
        return f"❌ Error: {e}"
