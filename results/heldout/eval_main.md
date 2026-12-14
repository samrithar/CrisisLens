# Main evaluation results

router: transformer | dense: True | NLI: True

## Retrieval (k=5)

| strategy | Recall@5 | nDCG@5 | Hit@5 | MRR | median ms |
|---|---|---|---|---|---|
| bm25 | 0.1576 | 0.1537 | 0.3636 | 0.2303 | 9.2 |
| tfidf | 0.1576 | 0.1388 | 0.3636 | 0.1727 | 7.74 |
| dense | 0.2985 | 0.2697 | 0.5455 | 0.3136 | 14.31 |
| graph | 0.053 | 0.0568 | 0.1818 | 0.1212 | 6.85 |
| rrf_equal | 0.1697 | 0.1703 | 0.3636 | 0.2424 | 15.05 |
| adaptive | 0.4985 | 0.4748 | 0.8182 | 0.6061 | 13.57 |

## Retrieval (k=8)

| strategy | Recall@8 | nDCG@8 | Hit@8 | MRR | median ms |
|---|---|---|---|---|---|
| bm25 | 0.2386 | 0.1728 | 0.4545 | 0.2417 | 6.58 |
| tfidf | 0.1477 | 0.1326 | 0.3636 | 0.1727 | 6.31 |
| dense | 0.322 | 0.2801 | 0.6364 | 0.325 | 12.25 |
| graph | 0.053 | 0.0568 | 0.1818 | 0.1212 | 6.54 |
| rrf_equal | 0.2689 | 0.2049 | 0.5455 | 0.2689 | 15.26 |
| adaptive | 0.7121 | 0.5602 | 1.0 | 0.6364 | 13.46 |

## Answers, baselines and ablations

| system | accuracy | numeric | text | abstain (unanswerable) | false abstention | attribution | median ms |
|---|---|---|---|---|---|---|---|
| naive_rag | 0.0769 | 0.0909 | None | 0.0 | 0.0 | None | 1.5 |
| full | 1.0 | 1.0 | None | 1.0 | 0.0 | 1.0 | 87.4 |
| -decomposition | 1.0 | 1.0 | None | 1.0 | 0.0 | 1.0 | 97.9 |
| -verification | 1.0 | 1.0 | None | 1.0 | 0.0 | 1.0 | 22.6 |
| -router(rrf_equal) | 0.9231 | 0.9091 | None | 1.0 | 0.0 | 1.0 | 93.4 |
| -metadata_filters | 0.9231 | 0.9091 | None | 1.0 | 0.0 | 1.0 | 100.1 |
| -fact_index | 1.0 | 1.0 | None | 1.0 | 0.0 | 1.0 | 98.3 |
| -graph | 1.0 | 1.0 | None | 1.0 | 0.0 | 1.0 | 97.5 |

## Multi-hop dependence

{"n": 1, "full_accuracy": 1.0, "no_decomposition_accuracy": 1.0, "naive_rag_accuracy": 0.0}

## Latency breakdown (median ms, full system)

{"route_ms": 6.4, "retrieve_reconcile_ms": 15.0, "nli_ms": 0.0, "verify_ms": 67.1, "total_ms": 87.4}

Router intent accuracy on eval queries: 0.8462