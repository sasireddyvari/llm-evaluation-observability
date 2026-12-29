# LLM Evaluation and Observability

A small RAG application demonstrating DeepEval, Ragas, Prometheus and Grafana without requiring a vector database or complex orchestration. Deterministic retrieval and extractive answers work offline. Optional model generation and judge evaluation are explicitly enabled by the operator.

## Architecture

```mermaid
flowchart LR
    A[Question] --> B[Keyword retrieval]
    B --> C[Extractive answer or optional LLM]
    C --> D[Response and operational metrics]
    E[Fixed evaluation cases] --> B
    C --> F[DeepEval and Ragas on demand]
    F --> G[Evaluation score histograms]
    D --> H[Prometheus]
    G --> H
    H --> I[Grafana]
```

## Implemented capabilities

- Developed a lightweight retrieval and answer pipeline using a small synthetic knowledge base.
- Integrated DeepEval answer relevancy, faithfulness, contextual precision and recall.
- Integrated independent Ragas faithfulness, context precision and recall metrics.
- Implemented an opt-in, authenticated evaluation endpoint using fixed reference cases; evaluation is not performed on every normal request.
- Established request latency, throughput, error, token and evaluation metrics with the Prometheus Python client.
- Added Docker Compose, Prometheus scraping and automatically provisioned Grafana dashboards, with automated API and metric tests.

## Run locally

```bash
cp .env.example .env
docker compose up --build
```

The default starts the application without paid model calls. For a smaller image set INSTALL_EVAL=0 in .env before building. Open:

- API documentation: http://localhost:8000/docs
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (admin / configured GRAFANA_PASSWORD)

All published ports bind to localhost. Change the local Grafana password before starting. Send a request:

```bash
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How long does standard shipping take?"}'
```

## Run DeepEval and Ragas

Use Python 3.11. The Compose image installs the evaluation dependencies by default. Set ENABLE_EVALUATION=1, OPENAI_API_KEY, JUDGE_MODEL (a model accessible to your account) and a strong EVAL_KEY of at least 24 characters in .env. Restart the stack after configuration. In your shell export the same evaluation key, then run:

```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Authorization: Bearer $EVAL_KEY"
```

This evaluates three fixed synthetic questions and reports each framework's actual scores separately. Judge calls may incur cost. Evaluation errors are returned as error types and do not generate fake scores. The default generation path is extractive; to compare generated answers set ENABLE_GENERATION=1 and GENERATOR_MODEL. The Python generation adapter can also use an operator-configured OPENAI_BASE_URL when run directly. The supplied judge integrations target OpenAI; private judge adaptation requires separate configuration and validation.

## Grafana metrics

| Metric | Meaning |
| --- | --- |
| rag_requests_total | Request counts by status |
| rag_request_duration_seconds | Latency distribution including errors |
| rag_tokens_total | Actual reported generation tokens, when available |
| rag_evaluation_score | Per-framework and per-metric score histogram |
| rag_evaluation_latest_score | Last successfully scored case per framework and metric (not suite average) |
| rag_evaluation_runs_total | Completed, partial or failed evaluation runs |

Grafana computes P95 latency, request rate, error ratio and interval-average evaluation scores from Prometheus. Scores appear only after successful evaluation and scraping. A separate latest-case gauge displays the first successful score even when an interval-average series has not accumulated enough samples. No synthetic placeholder scores are published. Missing token measurements are not treated as zero consumption.

## Testing

```bash
pip install -r requirements.txt
python -m pytest -q
```

Tests run without credentials and cover deterministic retrieval, API metrics, disabled evaluation, authentication, mocked score publication and invalid-score rejection. CI also checks imports of the optional evaluation libraries.

## Technical constraints

This is a single-worker, local learning and integration stack. The retrieval uses keyword overlap rather than embeddings; the fixed evaluation set is small. Judge metrics are not directly interchangeable or calibrated guarantees of correctness. Evaluation can be expensive and requires approved credentials; do not expose these local ports publicly or send sensitive data to unauthorized models. Production use requires service authentication, rate limits, TLS, resource limits, secret management and an asynchronous evaluation queue. The dashboard reflects measured observations only.

## Framework documentation

- [DeepEval](https://deepeval.com/docs/getting-started-rag)
- [Ragas](https://docs.ragas.io/en/v0.2.15/getstarted/evals/)
- [Prometheus](https://prometheus.io/docs/introduction/overview/)
- [Grafana](https://grafana.com/docs/grafana/latest/)
