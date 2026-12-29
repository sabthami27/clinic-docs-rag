# Clinic Docs RAG

Answers staff questions from clinic policy documents, names the section each answer came from, and declines when the policies don't cover the question.

All policies and questions here are **fictional**. There is no patient data, and this is not a source of medical advice.

## How it works

1. **Split:** each `##` section of a Markdown policy becomes one chunk.
2. **Retrieve:** TF-IDF with character n-grams ranks the chunks. BM25 and a hybrid are included for comparison.
3. **Check:** if the best score is below a threshold, the assistant declines and never calls a model.
4. **Answer:** an Ollama model writes the answer from the top three sections. With no model set, the best section is returned word for word.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m clinic_rag.app
```

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What happens after three missed appointments?"}'
```

To use a local model, start Ollama and set `OLLAMA_MODEL`, for example to `mistral`, before running the app.

## Results

`python -m clinic_rag.evaluate`, on 16 test questions kept separate from the 10 used to choose the threshold:

| Retriever | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| TF-IDF | 1.00 | 1.00 | 1.00 |
| BM25 | 0.92 | 0.92 | 0.92 |
| Hybrid | 0.92 | 1.00 | 0.96 |

| Threshold check | Result |
|---|---|
| Out-of-scope questions declined | 100% (4 of 4) |
| In-scope questions answered | 67% (8 of 12) |

The right section is always found, but the threshold is cautious and declines four questions it could answer. They use different words from the policy, such as "relative" for "family".

## Limits

- The dataset is very small, so these scores show how the method behaves, not how it would perform in a real clinic.
- The evaluation covers retrieval and the threshold, not the quality of model-written answers.
- There is no sign-in or access control.

## Next steps

- [ ] Add a Sentence-BERT retriever and see whether it answers more in-scope questions without losing refusals
- [ ] Score model-written answers for faithfulness to their sources
- [ ] Add more documents and questions written by someone else

## Tests

`python -m pytest -q`
