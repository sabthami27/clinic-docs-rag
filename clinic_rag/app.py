"""Small HTTP API: POST /ask {"question": "..."}"""
import os
from dataclasses import asdict

import requests
from flask import Flask, jsonify, request

from .answer import PolicyAssistant, ollama_generate
from .chunking import load_folder
from .evaluate import DATA

MAX_QUESTION = 500


def create_app(assistant=None):
    app = Flask(__name__)
    generate = ollama_generate if os.environ.get("OLLAMA_MODEL") else None
    assistant = assistant or PolicyAssistant(load_folder(DATA / "docs"), generate)

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/ask")
    def ask():
        body = request.get_json(silent=True)
        question = body.get("question") if isinstance(body, dict) else None
        if not isinstance(question, str) or not question.strip():
            return jsonify(error="Send JSON with a non-empty 'question'."), 400
        if len(question) > MAX_QUESTION:
            return jsonify(error=f"Keep the question under {MAX_QUESTION} characters."), 400
        try:
            return jsonify(asdict(assistant.ask(question)))
        except requests.RequestException:
            return jsonify(error="The language model is unavailable."), 503

    return app


if __name__ == "__main__":
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"), port=8000)
