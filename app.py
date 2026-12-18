from datetime import datetime
import os
from pathlib import Path
from dotenv import load_dotenv
from flask import Flask, redirect, render_template, request, session, url_for
from rag_engine import build_index, generate_answer, load_index, retrieve

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")
API_KEY = os.getenv("GEMINI_API_KEY")


class UploadedFileWrapper:
    def __init__(self, file_storage):
        self.name = file_storage.filename
        self._data = file_storage.read()

    def getvalue(self):
        return self._data


def _compact_chunks(results):
    compact = []
    for r in results or []:
        if isinstance(r, dict):
            compact.append(
                {
                    "source": r.get("source", "unknown"),
                    "chunk": r.get("chunk", r.get("chunk_id", r.get("chunk_index", 0))),
                    "score": round(float(r.get("score", 0.0)), 3),
                }
            )
    return compact


@app.route("/", methods=["GET", "POST"])
def index():
    chat_history = session.get("chat_history", [])
    status_msg = session.pop("status_msg", None)
    error_msg = session.pop("error_msg", None)
    top_k = int(session.get("top_k", 4))

    if not API_KEY:
        error_msg = "Add GEMINI_API_KEY to your .env file first."
    elif request.method == "POST":
        action = request.form.get("action")

        if action == "build":
            files = [f for f in request.files.getlist("documents") if f and f.filename]
            if not files:
                session["error_msg"] = "Please choose at least one file."
            else:
                try:
                    wrapped = [UploadedFileWrapper(f) for f in files]
                    count = build_index(wrapped, API_KEY)
                    session["status_msg"] = f"Indexed {count} chunks from {len(files)} file(s)."
                except Exception as exc:
                    session["error_msg"] = f"Build error: {exc}"
            return redirect(url_for("index"))

        elif action == "ask":
            question = request.form.get("question", "").strip()
            try:
                top_k = max(1, min(8, int(request.form.get("top_k", top_k))))
            except ValueError:
                top_k = 4
            session["top_k"] = top_k

            if not question:
                session["error_msg"] = "Please enter a question."
            else:
                now = datetime.now().strftime("%H:%M")
                try:
                    store = load_index()
                    results = retrieve(question, store, API_KEY, top_k=top_k)
                    llm_history = [
                        {"role": m["role"], "text": m["text"]}
                        for m in chat_history[-6:]
                    ]
                    answer = generate_answer(
                        question,
                        results,
                        API_KEY,
                        history=llm_history,
                    )

                    chat_history.append({"role": "user", "text": question, "time": now})
                    chat_history.append(
                        {
                            "role": "assistant",
                            "text": answer,
                            "time": now,
                            "chunks": _compact_chunks(results),
                        }
                    )
                    session["chat_history"] = chat_history[-30:]
                    session.modified = True
                except FileNotFoundError:
                    session["error_msg"] = "Build the knowledge base first."
                except Exception as exc:
                    session["error_msg"] = f"Answer error: {exc}"
            return redirect(url_for("index"))

    last_assistant = next(
        (m for m in reversed(chat_history) if m.get("role") == "assistant"),
        None,
    )
    last_user = next(
        (m for m in reversed(chat_history) if m.get("role") == "user"),
        None,
    )

    return render_template(
        "index.html",
        chat_history=chat_history,
        answer=last_assistant["text"] if last_assistant else None,
        results=last_assistant.get("chunks", []) if last_assistant else [],
        status_msg=status_msg,
        error_msg=error_msg,
        question=last_user["text"] if last_user else "",
        top_k=top_k,
    )


@app.route("/clear", methods=["POST"])
def clear_chat():
    session.pop("chat_history", None)
    session.pop("status_msg", None)
    session.pop("error_msg", None)
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
