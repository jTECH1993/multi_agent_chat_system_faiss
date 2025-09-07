from __future__ import annotations
import uuid
from typing import Dict, Any
from .memory import MemoryLayer
from .knowledge_base import seed_knowledge_base
from .agents import ResearchAgent, AnalysisAgent, MemoryAgent

def new_task_id()->str: return f"task-{uuid.uuid4().hex[:8]}"
class Coordinator:
    def __init__(self):
        self.memory=MemoryLayer(kb_seed=seed_knowledge_base())
        self.research=ResearchAgent(self.memory)
        self.analysis=AnalysisAgent(self.memory)
        self.memagent=MemoryAgent(self.memory)
    def _plan(self, query: str)->Dict[str, Any]:
        q=query.lower()
        if any(k in q for k in ["what did we learn","what did we discuss","earlier","before"]):
            return {"steps":["recall"]}
        research_triggers=["find","research","what are","what is","define","explain","recent","papers","types","transformer","reinforcement","rl","nn"]
        analysis_triggers=["analy","efficiency","trade","compare","recommend","which is better","summarize","vs"]
        need_research=any(k in q for k in research_triggers)
        need_analysis=any(k in q for k in analysis_triggers)
        if need_research and need_analysis: steps=["research","analysis","remember"]
        elif need_analysis: steps=["research","analysis","remember"]
        elif need_research: steps=["research","remember"]
        else: steps=["research","analysis","remember"]
        return {"steps": steps}
    def ask(self, user_query: str)->Dict[str, Any]:
        task_id=new_task_id()
        self.memory.add_conversation("user", user_query, {"task_id": task_id})
        plan=self._plan(user_query); trace=[f"[Coordinator] Task {task_id} plan: {plan['steps']}"]
        research_payload=None; final_answer=""; citations=[]
        try:
            for step in plan["steps"]:
                if step=="research":
                    payload=self.research.handle(task_id, user_query, top_k=5)
                    research_payload=payload; citations=payload.get("citations",[])
                    trace.append(f"[ResearchAgent] {payload['content']}")
                elif step=="analysis":
                    if research_payload is None:
                        research_payload=self.research.handle(task_id, user_query, top_k=5)
                        citations=research_payload.get("citations",[])
                        trace.append(f"[ResearchAgent:auto] {research_payload['content']}")
                    payload=self.analysis.handle(task_id, research_payload, user_query)
                    final_answer+=payload["content"]+"\n"
                    trace.append(f"[AnalysisAgent] {payload['content']}")
                elif step=="remember":
                    summary=(final_answer or (research_payload or {}).get("content",""))[:500]
                    self.memagent.remember(task_id, topic=user_query, summary=summary, provenance=citations)
                    trace.append("[MemoryAgent] Stored summary.")
                elif step=="recall":
                    payload=self.memagent.recall(task_id, user_query, top_k=5)
                    final_answer+=payload["content"]; trace.append("[MemoryAgent] Recall results.")
        except Exception as e:
            trace.append(f"[Coordinator] Error: {e}. Falling back to recall.")
            payload=self.memagent.recall(task_id, user_query, top_k=3)
            final_answer+=payload["content"]
        if not final_answer and research_payload:
            final_answer=research_payload["content"]
        self.memory.add_conversation("assistant", final_answer, {"task_id": task_id, "citations": citations})
        return {"task_id": task_id, "answer": final_answer.strip(), "trace": trace, "citations": citations, "plan": plan}
