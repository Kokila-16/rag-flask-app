import os
from datetime import datetime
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
    return [
        {
            "source": r.get("source", "unknown"),
            "chunk": r.get("chunk_id", r.get("chunk", "?")),
            "score": float(r.get("score", 0.0)),
        }
        for r in results
    ]


@app.route("/", methods=["GET", "POST"])
def index():
    answer = None
    results = []
    status_msg = None
    error_msg = None
    question = ""

    chat_history = session.get("chat_history", [])
    top_k = int(session.get("top_k", 4))

    if not API_KEY:
        error_msg = "Add GEMINI_API_KEY to your environment or .env file first."
    elif request.method == "POST":
        action = request.form.get("action")

        if action == "build":
            files = [f for f in request.files.getlist("documents") if f and f.filename]
            if not files:
                error_msg = "Please choose at least one file."
            else:
                try:
                    wrapped = [UploadedFileWrapper(f) for f in files]
                    count = build_index(wrapped, API_KEY)
                    status_msg = f"Indexed {count} chunks from {len(files)} file(s)."
                except Exception as exc:
                    error_msg = f"Build error: {exc}"

        elif action == "ask":
            question = request.form.get("question", "").strip()
            try:
                top_k = max(1, min(8, int(request.form.get("top_k", top_k))))
            except ValueError:
                top_k = 4
            session["top_k"] = top_k

            if not question:
                error_msg = "Please enter a question."
            else:
                try:
                    store = load_index()
                    results = retrieve(question, store, API_KEY, top_k=top_k)
                    answer = generate_answer(
                        question,
                        results,
                        API_KEY,
                        history=chat_history,
                    )
                    now_str = datetime.now().strftime("%H:%M")
                    chat_history.append({"role": "user", "text": question, "time": now_str})
                    chat_history.append({
                        "role": "assistant",
                        "text": answer,
                        "chunks": _compact_chunks(results),
                        "time": now_str,
                    })
                    chat_history = chat_history[-20:]
                    session["chat_history"] = chat_history
                    session.modified = True
                    question = ""
                except FileNotFoundError:
                    error_msg = "Build the knowledge base first."
                except Exception as exc:
                    error_msg = f"Answer error: {exc}"

    return render_template(
        "index.html",
        answer=answer,
        results=results,
        chat_history=chat_history,
        status_msg=status_msg,
        error_msg=error_msg,
        question=question,
        top_k=top_k,
    )


@app.route("/clear", methods=["POST"])
def clear_chat():
    session.pop("chat_history", None)
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
