import os
import sys
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from tools.rag_tool import search_lending_docs

load_dotenv()

question = " ".join(sys.argv[1:]) or "What credit score do I need for a personal loan?"

result = search_lending_docs(question, top_k=4)

if result["status"] != "ok":
    print(f"No answer: {result['status']} - {result['warnings']}")
    sys.exit()

matches = result["data"]["matches"]
context = "\n\n".join(m["text"] for m in matches)

model = (os.getenv("OLLAMA_MODEL") or "").strip()
if not model:
    print("Error: set OLLAMA_MODEL in .env (see .env.example).")
    sys.exit(1)

llm_kwargs = {
    "model": model,
    "base_url": (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip(),
    "num_ctx": int(os.getenv("OLLAMA_NUM_CTX") or 4096),
}
reasoning_env = (os.getenv("OLLAMA_REASONING") or "").strip().lower()
if reasoning_env in {"true", "1", "yes", "on"}:
    llm_kwargs["reasoning"] = True
elif reasoning_env in {"false", "0", "no", "off"}:
    llm_kwargs["reasoning"] = False

llm = ChatOllama(**llm_kwargs)

prompt = f"""Answer using ONLY the context below.
If the answer is not in the context, say you don't know.

Context:
{context}

Question: {question}
Answer:"""

print(llm.invoke(prompt).content)
