# Main evaluation results

router: rules | dense: False | NLI: False

## Retrieval (k=5)

| strategy | Recall@5 | nDCG@5 | Hit@5 | MRR | median ms |
|---|---|---|---|---|---|
| bm25 | 0.2113 | 0.2097 | 0.3962 | 0.2726 | 1.06 |
| tfidf | 0.2151 | 0.2093 | 0.4151 | 0.2638 | 1.05 |
| graph | 0.1742 | 0.1866 | 0.3774 | 0.2789 | 0.75 |
| rrf_equal | 0.2204 | 0.2342 | 0.566 | 0.3862 | 2.38 |
| adaptive | 0.2742 | 0.269 | 0.6038 | 0.4072 | 2.11 |

## Retrieval (k=8)

| strategy | Recall@8 | nDCG@8 | Hit@8 | MRR | median ms |
|---|---|---|---|---|---|
| bm25 | 0.2114 | 0.2099 | 0.4528 | 0.2804 | 1.11 |
| tfidf | 0.2148 | 0.2101 | 0.4906 | 0.2756 | 1.14 |
| graph | 0.1916 | 0.1933 | 0.566 | 0.3086 | 1.25 |
| rrf_equal | 0.2136 | 0.2257 | 0.5849 | 0.3885 | 3.64 |
| adaptive | 0.2985 | 0.2762 | 0.6792 | 0.4186 | 2.15 |

## Answers, baselines and ablations

| system | accuracy | numeric | text | abstain (unanswerable) | false abstention | attribution | median ms |
|---|---|---|---|---|---|---|---|
| naive_rag | 0.1311 | 0.1591 | 0.0909 | 0.0 | 0.0 | None | 1.1 |
| full | 0.6885 | 0.7727 | 0.2727 | 0.8333 | 0.0 | 0.6855 | 6.1 |
| -decomposition | 0.6557 | 0.7273 | 0.2727 | 0.8333 | 0.0 | 0.7233 | 5.3 |
| -verification | 0.6885 | 0.7727 | 0.2727 | 0.8333 | 0.0 | 0.6855 | 3.1 |
| -router(rrf_equal) | 0.6721 | 0.7727 | 0.1818 | 0.8333 | 0.0182 | 0.7115 | 6.3 |
| -metadata_filters | 0.6885 | 0.7727 | 0.2727 | 0.8333 | 0.0182 | 0.6987 | 6.0 |
| -fact_index | 0.4918 | 0.5 | 0.2727 | 0.8333 | 0.0545 | 0.4657 | 6.4 |
| -graph | 0.7213 | 0.7727 | 0.4545 | 0.8333 | 0.0182 | 0.7244 | 5.2 |

## Multi-hop dependence

{"n": 9, "full_accuracy": 0.6667, "no_decomposition_accuracy": 0.5556, "naive_rag_accuracy": 0.0}

## Latency breakdown (median ms, full system)

{"route_ms": 0.3, "retrieve_reconcile_ms": 3.0, "nli_ms": 0.0, "verify_ms": 2.1, "total_ms": 6.1}

Router intent accuracy on eval queries: 0.918