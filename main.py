# ============================================================
# main.py — Kalash AI CLI Entry Point
# Run this to start the chatbot in your terminal.
# ============================================================

from config import CONFIG
from memory import Memory
from llm_client import get_response
from rag_engine import RAGEngine
from tools.tool_manager import ToolManager
from utils import print_banner, save_conversation, print_tools_list


def main():
    print_banner()

    # Initialize all components
    memory  = Memory()          # Loads previous session from disk
    rag     = RAGEngine()       # Document search
    tools   = ToolManager()     # Calculator, code runner, web search

    # Load documents on startup
    print("[Init] Loading documents...")
    rag.load_documents()
    print(f"[Init] Vector store: {rag.count()} chunks")
    print(f"[Init] Model: {CONFIG['model_name']}")
    print("[Init] Ready!\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # ── Special commands ──────────────────────────────────
        if user_input.lower() == "quit":
            print("Goodbye! Keep building Kalash AI!")
            break
        elif user_input.lower() == "clear":
            memory.clear()
            continue
        elif user_input.lower() == "history":
            memory.show()
            continue
        elif user_input.lower() == "reload docs":
            rag.load_documents()
            continue
        elif user_input.lower() == "doc count":
            print(f"Indexed chunks: {rag.count()}")
            continue
        elif user_input.lower() == "tools":
            print_tools_list()
            continue
        elif user_input.lower() == "save":
            save_conversation(memory.get_history())
            continue

        # ── Tool detection & execution ────────────────────────
        tool_name, tool_result = tools.detect_and_run(user_input)
        if tool_name:
            print(f"\n[Tool: {tool_name}] {tool_result}\n")

        # ── Add user message to memory ────────────────────────
        memory.add("user", user_input)

        # ── Get AI response ───────────────────────────────────
        print("\nKalash AI: ", end="", flush=True)
        response = get_response(
            memory,
            rag_engine=rag,
            tool_result=tool_result,
            system_prompt=CONFIG["system_prompt"]
        )
        print(response)
        print()

        # ── Save AI response to memory ────────────────────────
        memory.add("assistant", response)


if __name__ == "__main__":
    main()
