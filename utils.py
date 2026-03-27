# ============================================================
# utils.py — Helper Utilities for Kalash AI
# ============================================================

import os
import json
from datetime import datetime


def print_banner():
    print("\n" + "="*55)
    print("         ██╗  ██╗ █████╗ ██╗      █████╗ ███████╗ ██╗  ")
    print("         ██║ ██╔╝██╔══██╗██║     ██╔══██╗██╔════╝ ██║  ")
    print("         █████╔╝ ███████║██║     ███████║███████╗ ███████╗")
    print("         ██╔═██╗ ██╔══██║██║     ██╔══██║╚════██║ ██╔══██╗")
    print("         ██║  ██╗██║  ██║███████╗██║  ██║███████║ ██║  ██║")
    print("         ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚══════╝ ╚═╝  ╚═╝")
    print("="*55)
    print("         Your Personal AI — Built From Scratch")
    print("="*55)
    print("Commands:")
    print("  history     — View conversation history")
    print("  clear       — Wipe memory")
    print("  reload docs — Re-index documents")
    print("  doc count   — Show indexed doc chunks")
    print("  tools       — List available tools")
    print("  save        — Save conversation to logs/")
    print("  quit        — Exit")
    print("="*55 + "\n")


def save_conversation(history, folder="logs"):
    os.makedirs(folder, exist_ok=True)
    filename = f"{folder}/chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"Saved to {filename}")


def print_tools_list():
    print("\nAvailable tools:")
    print("  calculator  — e.g. 'calculate 15% of 240'")
    print("  run_code    — e.g. 'run this code: ```python\\nprint(42)```'")
    print("  web_search  — e.g. 'search for latest Python news'")
    print("  read_file   — Kalash AI can read files you mention")
    print()
