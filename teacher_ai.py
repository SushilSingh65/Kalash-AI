# ============================================================
# teacher_ai.py — Phase 4: Multi-Teacher AI Learning System
#
# This is the CORE of Kalash AI's long-term vision.
# It sends questions to multiple AI "teachers" (GPT, Gemini, etc.),
# collects their answers, compares them, and saves the best
# answer as training data for fine-tuning Kalash AI itself.
#
# HOW TO USE:
#   1. Add your API keys to config.py → "teacher_apis"
#   2. Run: python teacher_ai.py
#   3. It generates dataset.jsonl which you use for fine-tuning
# ============================================================

import json
import os
import time
import requests
from config import CONFIG


# ── Question Bank ────────────────────────────────────────────
# These are starter questions. Add more in any category!
QUESTION_BANK = {
    "general": [
        "What is the difference between weather and climate?",
        "How does the immune system fight viruses?",
        "Explain how black holes are formed.",
        "What causes inflation in an economy?",
    ],
    "reasoning": [
        "If all roses are flowers and some flowers fade quickly, do all roses fade quickly?",
        "A bat and ball cost $1.10 total. The bat costs $1 more than the ball. How much is the ball?",
        "What comes next in this sequence: 2, 6, 12, 20, 30, ?",
    ],
    "coding": [
        "Write a Python function to check if a string is a palindrome.",
        "Explain what recursion is with a simple example.",
        "What is the difference between a list and a tuple in Python?",
        "Write a function that returns the nth Fibonacci number.",
    ],
    "math": [
        "What is the derivative of x^3 + 2x^2 - 5x + 7?",
        "Explain the Pythagorean theorem with an example.",
        "What is the probability of rolling two dice and getting a sum of 7?",
    ],
}


class TeacherAI:
    def __init__(self):
        self.dataset_file = CONFIG["dataset_file"]
        os.makedirs(os.path.dirname(self.dataset_file), exist_ok=True)
        self.keys = CONFIG["teacher_apis"]

    # ── Ask teachers ─────────────────────────────────────────

    def ask_all_teachers(self, question: str) -> dict:
        """Send a question to all available teachers and collect answers."""
        answers = {}

        # Always ask local Ollama (free, always available)
        answers["ollama"] = self._ask_ollama(question)

        # Ask OpenAI GPT if key provided
        if self.keys.get("openai"):
            answers["gpt"] = self._ask_openai(question)

        # Ask Google Gemini if key provided
        if self.keys.get("gemini"):
            answers["gemini"] = self._ask_gemini(question)

        return answers

    def _ask_ollama(self, question: str) -> str:
        try:
            payload = {
                "model": CONFIG["model_name"],
                "messages": [{"role": "user", "content": question}],
                "stream": False,
                "options": {"temperature": 0.3}  # lower temp for factual answers
            }
            r = requests.post(CONFIG["ollama_url"], json=payload, timeout=120)
            return r.json()["message"]["content"]
        except Exception as e:
            return f"ERROR: {e}"

    def _ask_openai(self, question: str) -> str:
        try:
            import openai
            client = openai.OpenAI(api_key=self.keys["openai"])
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": question}],
                temperature=0.3
            )
            return response.choices[0].message.content
        except ImportError:
            return "ERROR: pip install openai"
        except Exception as e:
            return f"ERROR: {e}"

    def _ask_gemini(self, question: str) -> str:
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.keys["gemini"])
            model = genai.GenerativeModel("gemini-pro")
            response = model.generate_content(question)
            return response.text
        except ImportError:
            return "ERROR: pip install google-generativeai"
        except Exception as e:
            return f"ERROR: {e}"

    # ── Selecting the best answer ─────────────────────────────

    def select_best_answer(self, question: str, answers: dict) -> str:
        """
        Simple quality filter:
        - Remove answers that errored
        - Pick the longest non-error answer as a baseline
        - In a real system you'd use a judge LLM here
        """
        valid = {k: v for k, v in answers.items()
                 if v and not v.startswith("ERROR")}
        if not valid:
            return None
        # Pick longest answer as proxy for most complete
        best = max(valid.values(), key=len)
        return best

    # ── Saving to dataset ────────────────────────────────────

    def save_to_dataset(self, question: str, best_answer: str, category: str):
        """
        Save in instruction-tuning format (Alpaca style):
        {"instruction": "...", "input": "", "output": "..."}
        """
        entry = {
            "instruction": question,
            "input":       "",
            "output":      best_answer,
            "category":    category
        }
        with open(self.dataset_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # ── Main generation loop ─────────────────────────────────

    def generate_dataset(self, max_questions: int = None):
        """
        Run through the question bank, ask all teachers,
        select best answers, and save to dataset.
        """
        print("\n" + "="*55)
        print("  Kalash AI — Multi-Teacher Dataset Generator")
        print("="*55)
        print(f"Dataset will be saved to: {self.dataset_file}\n")

        count = 0
        for category, questions in QUESTION_BANK.items():
            for question in questions:
                if max_questions and count >= max_questions:
                    break

                print(f"[{category}] Q: {question[:60]}...")
                answers = self.ask_all_teachers(question)

                for teacher, ans in answers.items():
                    status = "OK" if not ans.startswith("ERROR") else "FAIL"
                    print(f"  [{teacher}] {status}")

                best = self.select_best_answer(question, answers)
                if best:
                    self.save_to_dataset(question, best, category)
                    print(f"  Saved best answer ({len(best)} chars)\n")
                else:
                    print(f"  No valid answers. Skipping.\n")

                count += 1
                time.sleep(1)  # Rate limiting

        print(f"\nDone! Generated {count} training examples.")
        print(f"Dataset saved to: {self.dataset_file}")

    def show_dataset_stats(self):
        """Print stats about the generated dataset."""
        if not os.path.exists(self.dataset_file):
            print("No dataset file found yet. Run generate_dataset() first.")
            return
        entries = []
        with open(self.dataset_file, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        print(f"\nDataset stats:")
        print(f"  Total examples: {len(entries)}")
        cats = {}
        for e in entries:
            cats[e.get("category", "unknown")] = cats.get(e.get("category", "unknown"), 0) + 1
        for cat, cnt in cats.items():
            print(f"  {cat}: {cnt} examples")


if __name__ == "__main__":
    teacher = TeacherAI()
    teacher.generate_dataset()
    teacher.show_dataset_stats()
