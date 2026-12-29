import json

import pytest
import requests

from clinic_rag.answer import REFUSAL, PolicyAssistant
from clinic_rag.app import create_app
from clinic_rag.chunking import load_folder, split_markdown
from clinic_rag.evaluate import DATA, retrieval_metrics
from clinic_rag.retrieval import RETRIEVERS

CHUNKS = load_folder(DATA / "docs")


def test_split_keeps_section_names_and_skips_title():
    chunks = split_markdown("d", "# Title\nintro\n## One\na\nb\n## Empty\n## Two\nc")
    assert [(c.id, c.text) for c in chunks] == [("d#One", "a b"), ("d#Two", "c")]


def test_expected_sections_exist():
    ids = {c.id for c in CHUNKS}
    sets = json.loads((DATA / "eval.json").read_text(encoding="utf-8"))
    assert all(r["expected"] in ids for s in sets.values() for r in s if r["expected"])


@pytest.mark.parametrize("name", RETRIEVERS)
def test_retrievers_find_the_right_section(name):
    rows = json.loads((DATA / "eval.json").read_text(encoding="utf-8"))["test"]
    assert retrieval_metrics(RETRIEVERS[name](CHUNKS), rows)["hit@3"] >= 0.9


def test_answers_with_source():
    result = PolicyAssistant(CHUNKS).ask("What happens after three missed appointments?")
    assert result.answered and result.sources == ["appointments#Missed appointments"]


def test_refuses_without_calling_the_model():
    def fail(_):
        raise AssertionError("model should not be called")
    assert PolicyAssistant(CHUNKS, fail).ask("What is the capital of France?").text == REFUSAL


def test_model_gets_context_and_can_refuse():
    prompts = []
    assistant = PolicyAssistant(CHUNKS, lambda p: prompts.append(p) or REFUSAL)
    result = assistant.ask("What happens after three missed appointments?")
    assert "practice manager" in prompts[0]
    assert not result.answered and result.sources == []


@pytest.mark.parametrize("body", [None, [], {}, {"question": " "}, {"question": 5}, {"question": "x" * 501}])
def test_api_rejects_bad_input(body):
    assert create_app().test_client().post("/ask", json=body).status_code == 400


def test_api_answers():
    reply = create_app().test_client().post("/ask", json={"question": "How quickly is a complaint acknowledged?"})
    assert reply.status_code == 200 and "three working days" in reply.json["text"]


def test_api_reports_model_outage():
    def down(_):
        raise requests.ConnectionError
    client = create_app(PolicyAssistant(CHUNKS, down)).test_client()
    assert client.post("/ask", json={"question": "How quickly is a complaint acknowledged?"}).status_code == 503
