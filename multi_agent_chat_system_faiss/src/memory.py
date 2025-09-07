from __future__ import annotations
import time
from typing import List, Dict, Any
from .vectorstore import get_vector_store

class MemoryLayer:
    def __init__(self, kb_seed: List[Dict[str, Any]]):
        self.conversation_memory: List[Dict[str, Any]] = []
        self.knowledge_base: List[Dict[str, Any]] = kb_seed[:]
        self.agent_state_memory: List[Dict[str, Any]] = []
        self.kb_index = get_vector_store(True)
        for d in self.knowledge_base:
            self.kb_index.add(d["id"], f"{d['title']} {d['content']}")
        self.summary_index = get_vector_store(True)
    def now(self)->float: return time.time()
    def add_conversation(self, speaker: str, text: str, meta: Dict[str, Any] | None = None):
        self.conversation_memory.append({"timestamp": self.now(), "speaker": speaker, "text": text, "meta": meta or {}})
    def add_kb_fact(self, title: str, content: str, source: str) -> str:
        doc_id = f"kb:custom:{len(self.knowledge_base)+1}"
        self.knowledge_base.append({"id":doc_id,"title":title,"content":content,"source":source})
        self.kb_index.add(doc_id, f"{title} {content}")
        return doc_id
    def search_knowledge(self, query: str, top_k: int=5) -> List[Dict[str, Any]]:
        results=[]; seen=set()
        for doc_id, score in self.kb_index.search(query, top_k=top_k*2):
            doc = next((d for d in self.knowledge_base if d["id"]==doc_id), None)
            if doc and doc_id not in seen:
                seen.add(doc_id); rec=dict(doc); rec["score"]=float(score); results.append(rec)
        # keyword boost (optional)
        qwords=set(query.lower().split())
        for d in self.knowledge_base:
            t=(d["title"]+" "+d["content"]).lower()
            if any(w in t for w in qwords) and d["id"] not in seen:
                seen.add(d["id"]); results.append(dict(d, score=0.25))
        results.sort(key=lambda x:x.get("score",0.0), reverse=True)
        return results[:top_k]
    def record_agent_state(self, task_id: str, agent: str, summary: str, confidence: float=0.7, extra: Dict[str, Any] | None = None):
        rec={"timestamp": self.now(), "task_id": task_id, "agent": agent, "summary": summary, "confidence": confidence, "extra": extra or {}}
        self.agent_state_memory.append(rec)
        self.summary_index.add(f"state:{len(self.agent_state_memory)}", summary)
    def search_state_summaries(self, query: str, top_k: int=5) -> List[Dict[str, Any]]:
        hits=[]
        for doc_id, score in self.summary_index.search(query, top_k=top_k):
            try: i=int(doc_id.split(":")[1])-1
            except Exception: continue
            if 0<=i<len(self.agent_state_memory):
                rec=dict(self.agent_state_memory[i]); rec["score"]=float(score); hits.append(rec)
        hits.sort(key=lambda x:x.get("score",0.0), reverse=True)
        return hits
    def dump(self):
        return {"conversation_memory": self.conversation_memory, "knowledge_base": self.knowledge_base, "agent_state_memory": self.agent_state_memory}
