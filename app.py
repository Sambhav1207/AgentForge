import os
import tempfile
import streamlit as st
import hashlib
from agentforge.orchestrator import AgentForge
from agentforge.retrieval import DocumentRetriever

st.set_page_config(page_title="AgentForge", page_icon="⚙️", layout="wide")
st.title("⚙️ AgentForge")
st.caption("A local-first multi-agent workflow platform")
if "retriever" not in st.session_state:
    st.session_state.retriever = DocumentRetriever()

if "document_signature" not in st.session_state:
    st.session_state.document_signature = None

with st.sidebar:
    st.header("Runtime")
    mode = st.radio("Planner mode", ["Local fallback", "Ollama"])
    model = st.text_input("Ollama model", "llama3.2:3b", disabled=mode != "Ollama")
    base_url = st.text_input("Ollama URL", "http://localhost:11434", disabled=mode != "Ollama")
    st.divider()
    st.subheader("Knowledge files")
    docs = st.file_uploader("Upload PDF, TXT or MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if docs:
        signature_data = []

        for doc in docs:
            file_hash = hashlib.md5(
                doc.getvalue()
            ).hexdigest()

            signature_data.append(
                (doc.name, file_hash)
            )

        signature = tuple(signature_data)

        if signature != st.session_state.document_signature:
            st.session_state.retriever.clear()

            for doc in docs:
                try:
                    st.session_state.retriever.add_file(doc)
                except Exception as e:
                    st.error(f"Could not index {doc.name}: {e}")

            st.session_state.document_signature = signature

        st.caption(
            f"Indexed documents: {len(docs)}"
        )

        st.caption(
            f"Indexed text chunks: "
            f"{len(st.session_state.retriever.chunks)}"
        )
    else:
        if st.session_state.document_signature is not None:
            st.session_state.retriever.clear()
            st.session_state.document_signature = None

        st.caption("No documents indexed.")
    csv_file = st.file_uploader("Upload CSV for analysis", type=["csv"], key="csv_upload")

task = st.text_area("What would you like AgentForge to do?",
    "Calculate 25 * (18 + 4)", height=100,
    help="Try a calculation, ask to analyse an uploaded CSV, or search uploaded documents.")
run = st.button("Plan and execute", type="primary")
if run:
    if not task.strip():
        st.warning("Enter a task first.")
    else:
        csv_path = None
        if csv_file:
            suffix = os.path.splitext(csv_file.name)[1] or ".csv"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(csv_file.getvalue())
                csv_path = tmp.name
        system = AgentForge(mode, model, base_url, csv_path, st.session_state.retriever)
        with st.spinner("Planning, executing tools and verifying results..."):
            result = system.run(task)
        if csv_path and os.path.exists(csv_path):
            os.unlink(csv_path)
        if result["plan"].get("warning"):
            st.warning(result["plan"]["warning"])
        st.subheader("1. Plan")
        st.write(result["plan"]["goal"])
        for i, step in enumerate(result["plan"]["steps"], 1):
            st.write(f"{i}. **{step['tool']}** — {step.get('purpose','')}")
        st.caption(f"Planner: {result['plan']['planner']}")
        st.subheader("2. Tool outputs")
        if result["outputs"]:
            for output in result["outputs"]:
                with st.expander(f"Step {output['step']} · {output['tool']}"):
                    st.json(output["output"])
        else:
            st.info("No tools returned a successful result. Check the execution trace.")
        st.subheader("3. Verification")
        v = result["verification"]
        c1,c2,c3 = st.columns(3)
        c1.metric("Planned",v["steps_planned"]); c2.metric("Succeeded",v["steps_succeeded"]); c3.metric("Failed",v["steps_failed"])
        st.write(v["status"])
        st.caption(v["limitations"])
        st.subheader("4. Execution trace")
        st.json(result["trace"])
st.divider()
st.caption("Local prototype. Tool execution is restricted to the allow-listed functions; no arbitrary shell or code execution is exposed.")
