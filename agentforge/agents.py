class ExecutorAgent:
    def __init__(self, registry):
        self.registry = registry

    def run(self, plan):
        trace, outputs = [], []
        for index, step in enumerate(plan["steps"], start=1):
            tool = step["tool"]
            args = step.get("arguments", {})
            try:
                # Validate arguments by tool before passing to the allow-listed registry.
                if tool == "calculator" and not isinstance(args.get("expression"), str):
                    raise ValueError("calculator requires a string expression.")
                if tool == "document_search" and not isinstance(args.get("query"), str):
                    raise ValueError("document_search requires a string query.")
                result = self.registry.execute(tool, args)
                item = {"step": index, "tool": tool, "status": "success",
                        "purpose": step.get("purpose", ""), "output": result}
                outputs.append(item)
            except Exception as exc:
                item = {"step": index, "tool": tool, "status": "error",
                        "purpose": step.get("purpose", ""), "error": str(exc)}
            trace.append(item)
        return trace, outputs

class VerificationAgent:
    def verify(self, plan, trace):
        failed = [x for x in trace if x["status"] != "success"]
        successful = [x for x in trace if x["status"] == "success"]
        if not trace:
            status = "No actions were planned."
        elif failed:
            status = f"Partial result: {len(successful)} step(s) succeeded and {len(failed)} failed."
        else:
            status = f"All {len(successful)} planned tool step(s) completed."
        return {"status": status, "steps_planned": len(plan["steps"]),
                "steps_succeeded": len(successful), "steps_failed": len(failed),
                "limitations": "Verification checks tool execution status; it does not prove that every output is factually correct."}
