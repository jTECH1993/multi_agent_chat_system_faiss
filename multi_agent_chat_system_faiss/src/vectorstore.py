from __future__ import annotations
import math, re
from typing import Dict, List, Tuple, Optional
import numpy as np
try:
    import faiss  # type: ignore
    _FAISS_AVAILABLE = True
except Exception:
    _FAISS_AVAILABLE = False

_token_re = re.compile(r"[A-Za-z0-9]+")
def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _FAISS_AVAILABLE and _token_re.findall(text or "") or _token_re.findall(text or "")]

class _BaseStore:
    def add(self, doc_id: str, text: str): ...
    def remove(self, doc_id: str): ...
    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]: ...

class SimpleVectorStore(_BaseStore):
    def __init__(self):
        self.docs: Dict[str,str] = {}
        self.vocab: Dict[str,int] = {}
        self.df: Dict[str,int] = {}
        self.vecs: Dict[str, Dict[int,float]] = {}
        self._built = False
    def add(self, doc_id: str, text: str):
        self.docs[doc_id] = text; self._built = False
    def remove(self, doc_id: str):
        if doc_id in self.docs: del self.docs[doc_id]; self._built = False
    def _build(self):
        self.vocab.clear(); self.df.clear()
        for t in self.docs.values():
            for tok in set(tokenize(t)):
                self.df[tok] = self.df.get(tok,0)+1
        for i,tok in enumerate(sorted(self.df)): self.vocab[tok]=i
        N = max(len(self.docs),1)
        self.vecs.clear()
        for doc_id, t in self.docs.items():
            counts: Dict[int,float] = {}
            for tok in tokenize(t):
                if tok in self.vocab:
                    i=self.vocab[tok]; counts[i]=counts.get(i,0.0)+1.0
            vec={}
            for i,tf in counts.items():
                tok = next(k for k,v in self.vocab.items() if v==i)
                idf = math.log(N/(1.0+self.df.get(tok,0)))+1.0
                vec[i]=tf*idf
            norm = math.sqrt(sum(v*v for v in vec.values())) or 1.0
            self.vecs[doc_id] = {k:v/norm for k,v in vec.items()}
        self._built=True
    def _cos(self,a,b):
        if not a or not b: return 0.0
        if len(a)>len(b): a,b=b,a
        return sum(v*b.get(i,0.0) for i,v in a.items())
    def search(self,q,top_k=5):
        if not self._built: self._build()
        counts: Dict[int,float]={}
        for tok in tokenize(q):
            if tok in self.vocab:
                i=self.vocab[tok]; counts[i]=counts.get(i,0.0)+1.0
        N=max(len(self.docs),1)
        qv={}
        for i,tf in counts.items():
            tok = next(k for k,v in self.vocab.items() if v==i)
            idf = math.log(N/(1.0+self.df.get(tok,0)))+1.0
            qv[i]=tf*idf
        norm = math.sqrt(sum(v*v for v in qv.values())) or 1.0
        qv = {k:v/norm for k,v in qv.items()}
        scored=[(doc_id,self._cos(qv,vec)) for doc_id,vec in self.vecs.items()]
        scored.sort(key=lambda x:x[1],reverse=True)
        return scored[:top_k]

class FaissVectorStore(_BaseStore):
    def __init__(self):
        if not _FAISS_AVAILABLE: raise RuntimeError("FAISS not available")
        self.docs: Dict[str,str]={}
        self.vocab: Dict[str,int]={}
        self.df: Dict[str,int]={}
        self.idf: Optional[np.ndarray]=None
        self.doc_ids: List[str]=[]
        self.mat: Optional[np.ndarray]=None
        self.index=None
        self._built=False
    def add(self,doc_id: str,text: str):
        self.docs[doc_id]=text; self._built=False
    def remove(self,doc_id: str):
        if doc_id in self.docs: del self.docs[doc_id]; self._built=False
    def _build(self):
        self.vocab.clear(); self.df.clear()
        for t in self.docs.values():
            for tok in set(tokenize(t)):
                self.df[tok]=self.df.get(tok,0)+1
        vocab_list=sorted(self.df.keys())
        self.vocab={tok:i for i,tok in enumerate(vocab_list)}
        V=len(self.vocab); N=max(len(self.docs),1)
        self.idf=np.zeros((V,),dtype=np.float32)
        for tok,i in self.vocab.items():
            self.idf[i]=math.log(N/(1.0+self.df.get(tok,0)))+1.0
        self.doc_ids=list(self.docs.keys())
        mat=np.zeros((len(self.doc_ids), max(V,1)), dtype=np.float32)
        for r,doc_id in enumerate(self.doc_ids):
            counts: Dict[int,float]={}
            for tok in tokenize(self.docs[doc_id]):
                if tok in self.vocab:
                    i=self.vocab[tok]; counts[i]=counts.get(i,0.0)+1.0
            for i,tf in counts.items():
                mat[r,i]=tf
        if V>0: mat *= self.idf
        norms=np.linalg.norm(mat,axis=1,keepdims=True); norms[norms==0]=1.0
        mat = mat / norms
        import faiss  # noqa
        self.index = faiss.IndexFlatIP(max(V,1))
        self.index.add(mat.astype(np.float32))
        self.mat=mat; self._built=True
    def _encode_query(self, q: str)->np.ndarray:
        V=len(self.vocab)
        vec=np.zeros((1,max(V,1)),dtype=np.float32)
        counts: Dict[int,float]={}
        for tok in tokenize(q):
            if tok in self.vocab:
                i=self.vocab[tok]; counts[i]=counts.get(i,0.0)+1.0
        for i,tf in counts.items():
            vec[0,i]=tf
        if V>0 and self.idf is not None:
            vec *= self.idf
        n=np.linalg.norm(vec,axis=1,keepdims=True); n[n==0]=1.0
        return (vec/n).astype(np.float32)
    def search(self, query: str, top_k: int=5):
        if not self._built: self._build()
        if self.index is None: return []
        qv=self._encode_query(query)
        D,I=self.index.search(qv, top_k)
        out=[]
        for rank in range(I.shape[1]):
            idx=int(I[0,rank]); score=float(D[0,rank])
            if 0<=idx<len(self.doc_ids):
                out.append((self.doc_ids[idx], score))
        return out

def get_vector_store(use_faiss_preferred: bool=True) -> _BaseStore:
    if use_faiss_preferred and _FAISS_AVAILABLE:
        try: return FaissVectorStore()
        except Exception: pass
    return SimpleVectorStore()
