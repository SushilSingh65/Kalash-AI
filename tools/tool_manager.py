# ============================================================
# tools/tool_manager.py — Phase 3: Tool Usage
# Gives Kalash AI the ability to USE tools:
#   - calculator  (safe math evaluation)
#   - run_code    (execute Python snippets)
#   - web_search  (DuckDuckGo, no API key needed)
#   - read_file   (read a local text file)
#   - write_file  (save output to a file)
# ============================================================

import re
import subprocess
import tempfile
import os


class ToolManager:

    def detect_and_run(self, user_message: str):
        """
        Detect if a message needs a tool and run it.
        Returns (tool_name, result_string) or (None, None).
        """
        msg = user_message.lower().strip()

        # ── Calculator ───────────────────────────────────────
        # Triggers: "calculate", "what is 2+2", "compute", "solve"
        calc_triggers = ["calculate", "compute", "what is ", "solve ", "eval "]
        if any(t in msg for t in calc_triggers):
            expr = self._extract_math(user_message)
            if expr:
                return "calculator", self.calculator(expr)

        # ── Code runner ──────────────────────────────────────
        # Triggers: "run this code", "execute", triple backtick python
        if any(t in msg for t in ["run this", "execute this", "run the code", "```python"]):
            code = self._extract_code(user_message)
            if code:
                return "run_code", self.run_python(code)

        # ── Web search ───────────────────────────────────────
        # Triggers: "search for", "look up", "find online"
        if any(t in msg for t in ["search for", "look up", "search the web", "find online", "google"]):
            query = self._extract_search_query(user_message)
            if query:
                return "web_search", self.web_search(query)

        return None, None

    # ── Tool implementations ─────────────────────────────────

    def calculator(self, expression: str) -> str:
        """Safely evaluate a math expression."""
        try:
            # Only allow safe characters
            safe = re.sub(r"[^0-9+\-*/().% ]", "", expression)
            if not safe.strip():
                return "Could not parse the math expression."
            result = eval(safe, {"__builtins__": {}})
            return f"Calculator result: {expression.strip()} = {result}"
        except Exception as e:
            return f"Calculator error: {e}"

    def run_python(self, code: str) -> str:
        """Run a Python code snippet in a safe subprocess."""
        try:
            with tempfile.NamedTemporaryFile(suffix=".py", mode="w",
                                             delete=False, encoding="utf-8") as f:
                f.write(code)
                tmpfile = f.name
            result = subprocess.run(
                ["python", tmpfile],
                capture_output=True, text=True, timeout=10
            )
            os.unlink(tmpfile)
            output = result.stdout.strip() or result.stderr.strip()
            return f"Code output:\n{output}" if output else "Code ran successfully (no output)."
        except subprocess.TimeoutExpired:
            return "Code timed out (10 seconds limit)."
        except Exception as e:
            return f"Code execution error: {e}"

    def web_search(self, query: str) -> str:
        """Search DuckDuckGo (no API key needed) and return top results."""
        try:
            from duckduckgo_search import DDGS
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=3):
                    results.append(f"• {r['title']}\n  {r['body'][:200]}\n  URL: {r['href']}")
            if results:
                return "Web search results:\n\n" + "\n\n".join(results)
            return "No results found."
        except ImportError:
            return ("Web search requires: pip install duckduckgo-search\n"
                    "Run that command and restart.")
        except Exception as e:
            return f"Search error: {e}"

    def read_file(self, filepath: str) -> str:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            return f"File contents of '{filepath}':\n\n{content[:2000]}"
        except Exception as e:
            return f"Could not read file: {e}"

    def write_file(self, filepath: str, content: str) -> str:
        try:
            os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Saved to '{filepath}' successfully."
        except Exception as e:
            return f"Could not write file: {e}"

    # ── Helpers ──────────────────────────────────────────────

    def _extract_math(self, text):
        match = re.search(r"[\d][\d\s+\-*/().%^]+", text)
        return match.group(0).strip() if match else None

    def _extract_code(self, text):
        match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        # If no code block, return None
        return None

    def _extract_search_query(self, text):
        for phrase in ["search for", "look up", "google", "search the web for",
                       "find online", "search"]:
            idx = text.lower().find(phrase)
            if idx != -1:
                return text[idx + len(phrase):].strip().strip('"\'')
        return text.strip()
