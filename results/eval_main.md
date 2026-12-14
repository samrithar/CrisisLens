# Main evaluation results

router: transformer | dense: True | NLI: True

## Retrieval (k=5)

| strategy | Recall@5 | nDCG@5 | Hit@5 | MRR | median ms |
|---|---|---|---|---|---|
| bm25 | 0.2038 | 0.2011 | 0.3774 | 0.2547 | 6.77 |
| tfidf | 0.2113 | 0.2067 | 0.4151 | 0.2648 | 6.49 |
| dense | 0.3525 | 0.3336 | 0.6604 | 0.4553 | 12.36 |
| graph | 0.1818 | 0.1928 | 0.3774 | 0.2821 | 6.25 |
| rrf_equal | 0.2783 | 0.2711 | 0.6415 | 0.4258 | 14.59 |
| adaptive | 0.3204 | 0.3026 | 0.717 | 0.4657 | 14.21 |

## Retrieval (k=8)

| strategy | Recall@8 | nDCG@8 | Hit@8 | MRR | median ms |
|---|---|---|---|---|---|
| bm25 | 0.2114 | 0.2069 | 0.4528 | 0.2656 | 6.78 |
| tfidf | 0.21 | 0.2067 | 0.4906 | 0.2766 | 5.89 |
| dense | 0.3162 | 0.3014 | 0.717 | 0.464 | 10.7 |
| graph | 0.1964 | 0.1976 | 0.566 | 0.3117 | 5.73 |
| rrf_equal | 0.2898 | 0.2679 | 0.717 | 0.4368 | 14.64 |
| adaptive | 0.3407 | 0.3105 | 0.7736 | 0.4739 | 14.27 |

## Answers, baselines and ablations

| system | accuracy | numeric | text | abstain (unanswerable) | false abstention | attribution | median ms |
|---|---|---|---|---|---|---|---|
| naive_rag | 0.1311 | 0.1591 | 0.0909 | 0.0 | 0.0 | None | 1.3 |
| full | 0.6885 | 0.7955 | 0.1818 | 0.8333 | 0.0 | 0.6965 | 113.7 |
| -decomposition | 0.6557 | 0.75 | 0.1818 | 0.8333 | 0.0 | 0.7296 | 108.8 |
| -verification | 0.6885 | 0.7955 | 0.1818 | 0.8333 | 0.0 | 0.6965 | 22.0 |
| -router(rrf_equal) | 0.6885 | 0.7727 | 0.2727 | 0.8333 | 0.0182 | 0.7035 | 119.2 |
| -metadata_filters | 0.6721 | 0.7727 | 0.1818 | 0.8333 | 0.0182 | 0.6907 | 118.8 |
| -fact_index | 0.5574 | 0.6136 | 0.1818 | 0.8333 | 0.0364 | 0.5317 | 117.2 |
| -graph | 0.7049 | 0.7955 | 0.2727 | 0.8333 | 0.0 | 0.7217 | 122.8 |

## Multi-hop dependence

{"n": 9, "full_accuracy": 0.6667, "no_decomposition_accuracy": 0.5556, "naive_rag_accuracy": 0.0}

## Latency breakdown (median ms, full system)

{"route_ms": 6.0, "retrieve_reconcile_ms": 14.5, "nli_ms": 0.0, "verify_ms": 88.8, "total_ms": 113.7}

Router intent accuracy on eval queries: 0.8197