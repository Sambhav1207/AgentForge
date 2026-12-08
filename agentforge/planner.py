
import json
import re
import requests

ALLOWED_TOOLS = {"calculator", "csv_analyzer", "document_search"}

CSV_KEYWORDS = [
    "csv", "spreadsheet", "dataset", "dataframe",
    "data quality", "quality audit", "missing values",
    "duplicate rows", "duplicate records", "duplicate ids",
    "duplicate emails", "invalid emails", "invalid websites",
    "invalid urls", "invalid dates", "quality score",
    "analyze data", "analyse data", "analyze the data",
    "analyse the data", "profile data"
]

DOCUMENT_KEYWORDS = [
    "document", "pdf", "policy", "uploaded file",
    "uploaded document", "search my", "search document"
]


class PlannerAgent:
    def __init__(
        self,
        mode="Local fallback",
        model="llama3.2:3b",
        base_url="http://localhost:11434"
    ):
        self.mode = mode
        self.model = model
        self.base_url = base_url.rstrip("/")

    def plan(self, task):
        text = task.lower()

        # Route explicit CSV/data audit requests directly.
        if any(keyword in text for keyword in CSV_KEYWORDS):
            return {
                "goal": task.strip(),
                "steps": [{
                    "tool": "csv_analyzer",
                    "arguments": {},
                    "purpose": "Perform a complete CSV data quality analysis"
                }],
                "planner": "Rule-based routing + " +
                           ("Ollama" if self.mode == "Ollama" else "Local fallback")
            }

        if self.mode == "Ollama":
            try:
                return self._ollama_plan(task)
            except Exception as exc:
                result = self._fallback_plan(task)
                result["warning"] = (
                    f"Local model unavailable; fallback used "
                    f"({type(exc).__name__})."
                )
                return result

        return self._fallback_plan(task)

    def _ollama_plan(self, task):
        prompt = f"""
You are a task planning agent.

Return ONLY valid JSON using this schema:
{{
  "goal": "short goal",
  "steps": [
    {{
      "tool": "calculator|csv_analyzer|document_search",
      "arguments": {{}},
      "purpose": "explanation"
    }}
  ]
}}

Available tools:

1. calculator
   Use ONLY for actual arithmetic expressions.
   Arguments: {{"expression": "25 * (10 + 5)"}}

2. csv_analyzer
   Use for analysing uploaded CSV files.
   It can calculate quality scores, identify duplicates,
   validate emails, URLs and dates, and generate recommendations.
   Arguments: {{}}

3. document_search
   Use to retrieve information from uploaded documents.
   Arguments: {{"query": "search phrase"}}

IMPORTANT:
- Never use calculator to calculate a data quality score.
- Never use calculator to generate recommendations.
- Never use document_search for CSV analysis.
- Use csv_analyzer for all CSV auditing and data profiling.
- Do not invent tool names or arguments.
- Use only tools needed for the task.

Task: {task}
"""

        response = requests.post(
            self.base_url + "/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "format": "json"
            },
            timeout=60
        )

        response.raise_for_status()

        data = json.loads(response.json()["response"])

        steps = []

        for step in data.get("steps", []):
            tool = step.get("tool")
            arguments = step.get("arguments", {})

            if (
                tool in ALLOWED_TOOLS
                and isinstance(arguments, dict)
            ):
                # Prevent calculator from receiving invalid expressions.
                if tool == "calculator":
                    expression = arguments.get("expression", "")
                    if not isinstance(expression, str) or not expression.strip():
                        continue

                steps.append({
                    "tool": tool,
                    "arguments": arguments,
                    "purpose": str(step.get("purpose", tool))
                })

        if not steps:
            raise ValueError("Model returned no valid tool steps.")

        return {
            "goal": str(data.get("goal", task)),
            "steps": steps,
            "planner": "Ollama"
        }

    def _fallback_plan(self, task):
        text = task.lower()
        steps = []

        # Actual arithmetic only.
        if any(x in text for x in [
            "calculate", "compute", "what is", "evaluate"
        ]):
            match = re.search(
                r"[-+*/().\d\s]+$",
                task.strip()
            )

            if match and any(ch.isdigit() for ch in match.group(0)):
                expression = match.group(0).strip()

                steps.append({
                    "tool": "calculator",
                    "arguments": {"expression": expression},
                    "purpose": "Evaluate the requested arithmetic"
                })

        # Document retrieval.
        elif any(x in text for x in DOCUMENT_KEYWORDS):
            steps.append({
                "tool": "document_search",
                "arguments": {"query": task},
                "purpose": "Retrieve relevant passages from uploaded documents"
            })

        if not steps:
            steps.append({
                "tool": "document_search",
                "arguments": {"query": task},
                "purpose": "Search uploaded knowledge for the task"
            })

        return {
            "goal": task.strip(),
            "steps": steps,
            "planner": "Local fallback"
        }
