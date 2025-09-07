from __future__ import annotations
from typing import Dict, Any, List

class ResearchAgent:
    def __init__(self, memory): self.memory = memory
    def handle(self, task_id: str, query: str, top_k: int=5) -> Dict[str, Any]:
        results = self.memory.search_knowledge(query, top_k=top_k)
        content = "\n".join([f"- {r['title']} (source: {r['source']})" for r in results])
        citations = [{"id":r["id"],"title":r["title"],"source":r["source"],"score":round(r.get("score",0.0),3)} for r in results]
        confidence = 0.6 + 0.1*min(len(results),3)
        self.memory.record_agent_state(task_id, "ResearchAgent", f"Retrieved {len(results)} items for '{query}'", confidence, {"citations": citations})
        return {"agent":"ResearchAgent","content":content,"citations":citations,"confidence":round(confidence,3)}

class AnalysisAgent:
    def __init__(self, memory): self.memory = memory
    def _compare_notes(self, items: List[Dict[str, Any]])->str:
        notes=[]; titles=" ".join([i.get("title","") for i in items]).lower()
        if any(k in titles for k in ["optimizer","optimization","adam","sgd"]):
            notes.append("Adam/AdamW converge faster; SGD+momentum may generalize better.")
        if "transformer" in titles:
            notes.append("Transformers parallelize sequences; attention cost is quadratic; sparse/linear attention helps long contexts.")
        if not notes: notes.append("Compare accuracy, compute/memory, latency, and data requirements.")
        return " ".join(notes)
    def handle(self, task_id: str, research_payload: Dict[str, Any], instruction: str)->Dict[str, Any]:
        citations = research_payload.get("citations", [])
        items = [{"title":c.get("title",""), "source":c.get("source","")} for c in citations]
        if any(k in instruction.lower() for k in ["what is","what are","define","explain"]):
            text=("A neural network is a layered computational model of interconnected units (neurons) that learn weights "
                  "to map inputs to outputs by minimizing a loss. Types: FNN, CNN (images), RNN/LSTM/GRU (sequences), "
                  "and transformers (self-attention).")
        else:
            text=""
        if any(k in instruction.lower() for k in ["efficiency","trade","trade-off","tradeoffs"]):
            text += " Transformers train in parallel; attention is O(n^2). Consider sparse/linear attention for long sequences. "
        if any(k in instruction.lower() for k in ["compare","recommend","vs","which is better"]):
            text += " " + self._compare_notes(items)
        if not text: text="Analyzed retrieved items and summarized key points relevant to the request."
        confidence = 0.6 + 0.05*len(items)
        self.memory.record_agent_state(task_id, "AnalysisAgent", text[:200], confidence, {"citations": citations})
        return {"agent":"AnalysisAgent","content":text,"citations":citations,"confidence":round(confidence,3)}

class MemoryAgent:
    def __init__(self, memory): self.memory=memory
    def remember(self, task_id: str, topic: str, summary: str, provenance: List[Dict[str, Any]]|None=None)->Dict[str, Any]:
        prov="; ".join([f"{p.get('title','?')}@{p.get('source','?')}" for p in (provenance or [])])
        doc_id=self.memory.add_kb_fact(title=f"Learned: {topic}", content=summary, source=f"memory:{prov or 'manual'}")
        msg=f"Stored summary under {doc_id}"
        self.memory.record_agent_state(task_id, "MemoryAgent", msg, 0.8, {"doc_id": doc_id})
        return {"agent":"MemoryAgent","content":msg,"doc_id":doc_id,"confidence":0.8}
    def recall(self, task_id: str, query: str, top_k: int=5)->Dict[str, Any]:
        state_hits=self.memory.search_state_summaries(query, top_k=top_k)
        kb_hits=self.memory.search_knowledge(query, top_k=top_k)
        text=[]
        if state_hits:
            text.append("From agent-state memory:")
            for h in state_hits: text.append(f"- [{h['agent']}] {h['summary']} (conf={round(h['confidence'],2)})")
        if kb_hits:
            text.append("From knowledge base:")
            for r in kb_hits: text.append(f"- {r['title']} (source: {r['source']})")
        final="\n".join(text) if text else "No prior memory found."
        self.memory.record_agent_state(task_id, "MemoryAgent", f"Recall for '{query}'", 0.7, {"state_hits": len(state_hits), "kb_hits": len(kb_hits)})
        return {"agent":"MemoryAgent","content":final,"confidence":0.7}
