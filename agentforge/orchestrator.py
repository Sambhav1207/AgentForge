from .planner import PlannerAgent
from .agents import ExecutorAgent, VerificationAgent
from .tools import ToolRegistry

class AgentForge:
    def __init__(self, mode="Local fallback", model="llama3.2:3b",
                 base_url="http://localhost:11434", csv_path=None, retriever=None):
        self.planner = PlannerAgent(mode, model, base_url)
        self.registry = ToolRegistry(csv_path=csv_path, retriever=retriever)
        self.executor = ExecutorAgent(self.registry)
        self.verifier = VerificationAgent()

    def run(self, task):
        plan = self.planner.plan(task)
        trace, outputs = self.executor.run(plan)
        verification = self.verifier.verify(plan, trace)
        return {"plan": plan, "trace": trace, "outputs": outputs, "verification": verification}
