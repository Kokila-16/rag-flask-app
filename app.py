import os
from pathlib import Path
from flask import Flask, render_template, request
from dotenv import load_dotenv
from rag_engine import build_index, load_index, retrieve, generate_answer

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
API_KEY = os.getenv("GEMINI_API_KEY")


class UploadedFileWrapper:
    def __init__(self, file_storage):
        self.name = file_storage.filename
        self._data = file_storage.read()

    def getvalue(self):
        return self._data


@app.route("/", methods=["GET", "POST"])
def index():
    answer = None
    results = []
    status_msg = None
    error_msg = None
    question = ""
    top_k = 4

    if not API_KEY:
        error_msg = "Add GEMINI_API_KEY to your .env file first."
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
                top_k = int(request.form.get("top_k", 4))
            except ValueError:
                top_k = 4

            if not question:
                error_msg = "Please enter a question."
            else:
                try:
                    store = load_index()
                    results = retrieve(question, store, API_KEY, top_k=top_k)
                    answer = generate_answer(question, results, API_KEY)
                except FileNotFoundError:
                    error_msg = "Build the knowledge base first."
                except Exception as exc:
                    error_msg = f"Answer error: {exc}"

    return render_template(
        "index.html",
        answer=answer,
        results=results,
        status_msg=status_msg,
        error_msg=error_msg,
        question=question,
        top_k=top_k,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
