from __future__ import annotations
from .coordinator import Coordinator
def main():
    print("Interactive Multi-Agent Console (FAISS). Type 'exit' to quit.")
    C=Coordinator()
    while True:
        try: q=input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!"); break
        if q.lower() in {"exit","quit"}: print("Bye!"); break
        result=C.ask(q)
        print("\n--- Trace ---"); [print(t) for t in result["trace"]]
        print("\nAssistant>\n"+result["answer"])
if __name__=="__main__": main()
