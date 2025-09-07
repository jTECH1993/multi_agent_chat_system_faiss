from __future__ import annotations
import os, datetime
from .coordinator import Coordinator
OUTDIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
def save_output(name: str, result: dict):
    path=os.path.join(OUTDIR, name)
    lines=[f"=== {name} ===", f"Time: {datetime.datetime.now().isoformat()}", f"Task ID: {result['task_id']}", "", "---- TRACE ----"]
    lines+=result["trace"]; lines+=["", "---- ANSWER ----", result["answer"], ""]
    if result.get("citations"):
        lines.append("---- CITATIONS ----")
        for c in result["citations"]:
            lines.append(f"- {c['title']} ({c['source']}) score={c.get('score')} id={c['id']}")
    with open(path,"w",encoding="utf-8") as f: f.write("\n".join(lines))
    print(f"Wrote {path}")
def main():
    os.makedirs(OUTDIR, exist_ok=True)
    C=Coordinator()
    save_output("simple_query.txt", C.ask("What are the main types of neural networks?"))
    save_output("complex_query.txt", C.ask("Research transformer architectures, analyze their computational efficiency, and summarize key trade-offs."))
    save_output("memory_test.txt", C.ask("What did we discuss about neural networks earlier?"))
    save_output("multi_step.txt", C.ask("Find recent papers on reinforcement learning, analyze their methodologies, and identify common challenges."))
    save_output("collaborative.txt", C.ask("Compare two machine-learning approaches and recommend which is better for our use case."))
    print("\nAll scenarios executed. Check the outputs/ folder.")
if __name__=="__main__": main()
