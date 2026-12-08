# AgentForge — Multi-Agent AI Automation Platform

AgentForge is a general-purpose, local-first agent workflow application. It accepts a task, creates a structured plan, selects tools, executes approved steps, verifies the result, and displays an execution trace.

It is designed as a portfolio project across AI engineering, software engineering, data analysis, document workflows and automation—not for one particular company or industry.

## What works in this starter

- **Planner:** uses Ollama if configured; otherwise a deterministic local planner.
- **Tool registry:** exposes a calculator, CSV analysis and document search tools.
- **Document retrieval:** indexes uploaded TXT/MD/PDF content with TF-IDF and retrieves relevant passages.
- **Execution:** runs selected tools and records outputs.
- **Verifier:** checks that each planned tool produced an output and flags failures.
- **UI:** Streamlit interface with task input, file upload, configuration and execution trace.
- **Tests:** basic tests for calculator safety, CSV analysis and retrieval.

## Requirements

- Python 3.10+
- Windows, macOS or Linux
- Optional: Ollama for local LLM inference. No paid API key is required.

## Windows setup (PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

## Run without an LLM

Choose **Local fallback** in the sidebar. The fallback supports task patterns such as:
- `Calculate 25 * (18 + 4)`
- `Analyse the uploaded CSV and show summary statistics`
- `Search my uploaded documents for the refund policy`

Upload a CSV for data analysis, or TXT/MD/PDF documents for retrieval.

## Optional local LLM with Ollama

1. Install Ollama: https://ollama.com/
2. In a terminal run:

```powershell
ollama pull llama3.2:3b
ollama serve
```

3. Select **Ollama** in the AgentForge sidebar. Default model: `llama3.2:3b`.

The planner asks the model to return a constrained JSON plan. Tool names are allow-listed and tool arguments are validated before execution. If Ollama is unavailable or returns invalid output, the app uses the local fallback planner.

Model performance depends on available RAM/VRAM. You can still use the app without downloading a model.

## Project architecture

```text
User task + uploaded files
          |
     Orchestrator
          |
     Planner Agent
          |
     Tool selection
       /   |    \
 Calculator CSV  Document Search
       \   |    /
     Execution log
          |
    Verification Agent
          |
    Final report + trace
```

## Important limitations

- This is a local prototype, not a production autonomous agent platform.
- The fallback planner is rule-based; it is not an LLM.
- Document search uses TF-IDF lexical retrieval, not semantic embeddings.
- CSV analysis runs locally on the uploaded file.
- There is no unrestricted shell, code execution, browser automation or external web search.
- Uploaded files are processed in the current Streamlit session; persistent memory and multi-user authentication are not implemented.

## Tests

```powershell
pytest -q
```

## Interview explanation

"I built a local-first multi-agent workflow prototype. The planner converts a natural-language request into a constrained plan, the tool registry exposes specific capabilities, and the orchestrator validates tool names and arguments before execution. I implemented CSV analysis, safe arithmetic and retrieval over uploaded documents. A verification stage checks tool outcomes and the UI exposes the execution trace. Ollama can provide local LLM-based planning, while a deterministic fallback keeps the application usable without API credentials."

## Next engineering milestones

1. Add SQLite-backed task history and persistent user memory.
2. Replace the simple planner with a LangGraph state machine.
3. Add semantic embeddings and chunk-level citations for document retrieval.
4. Add a permission/approval step for tools with side effects.
5. Add integration tests and Docker deployment.
