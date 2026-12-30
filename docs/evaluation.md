# Evaluation

Download the benchmark JSONL from the [OPERA evaluation splits on Hugging Face](https://huggingface.co/Ameame1002/OPERA/tree/main/test). This example uses MuSiQue.

```bash
hf download Ameame1002/OPERA test/musique_1000.jsonl --local-dir evaluation_data
python evaluate.py prepare evaluation_data/test/musique_1000.jsonl questions.jsonl references.jsonl
./run.sh --corpus opera --jsonl < questions.jsonl > predictions.jsonl
python evaluate.py score predictions.jsonl references.jsonl --details scores.jsonl
```

Evaluation files contain one JSON record per line.

```json
{"id":"q1","question":"Where is the Louvre?","references":["Paris","Paris, France"]}
```

Inference accepts only `id` and `question`. Only question text reaches the agents. Add `--events` to record request hashes, cache hits, token usage, and post-chain rule-override `audit` metadata.

The [scorer](../src/opera/metrics.py) matches IDs and questions, takes the best EM and token F1 over aliases and reports percentages. Empty answers score zero. Missing or duplicate predictions stop evaluation.
