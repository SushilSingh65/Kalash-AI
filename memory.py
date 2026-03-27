# ============================================================
# memory.py — Persistent Chat Memory
# Saves every conversation to disk so Kalash AI remembers
# you even after you close and reopen the program.
# ============================================================

import json
import os
from config import CONFIG


class Memory:
    def __init__(self):
        self.filepath = CONFIG["memory_file"]
        self.max_history = CONFIG["max_history"]
        self.history = self._load()

    def _load(self):
        """Load history from JSON file if it exists."""
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if data:
                        print(f"[Memory] Loaded {len(data)} messages from previous session.")
                    return data
            except Exception:
                return []
        return []

    def _save(self):
        """Save current history to disk after every message."""
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)

    def add(self, role: str, content: str):
        """Add a message (role = 'user' or 'assistant') and save."""
        self.history.append({"role": role, "content": content})
        # Trim to keep only last N exchanges
        if len(self.history) > self.max_history * 2:
            self.history = self.history[-(self.max_history * 2):]
        self._save()

    def get_history(self):
        return self.history

    def clear(self):
        self.history = []
        self._save()
        print("[Memory] Cleared.")

    def show(self):
        if not self.history:
            print("[Memory] No history yet.")
            return
        print("\n--- Conversation History ---")
        for msg in self.history:
            label = "You" if msg["role"] == "user" else "Kalash AI"
            snippet = msg["content"][:100].replace("\n", " ")
            print(f"  [{label}]: {snippet}...")
        print("----------------------------\n")
