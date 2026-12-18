Relevance cut-off for farm_rag · 1922 questions against 2039 answers, 30 off-topic questions · rule: keep 99% of the correct answers served (top 4)

## cross-encoder score (cross-encoder/ms-marco-MiniLM-L-6-v2)

**Cut-off: -7.25**

| cut-off | correct answers kept | served correct kept | served wrong dropped | no passage when the answer is missing | off-topic: no passage |
|---|---|---|---|---|---|
| -10.43 | 95.0% | 100.0% | 0.1% | 0.1% | 56.7% |
| -9.14 | 90.0% | 99.8% | 1.2% | 0.2% | 80.0% |
| -8.2 | 86.8% | 99.5% | 2.6% | 0.7% | 80.0% |
| -7.25 ← | 83.8% | 99.0% | 4.2% | 1.5% | 83.3% |
| -4.79 | 78.1% | 97.9% | 8.7% | 4.6% | 90.0% |
| -1.15 | 70.1% | 94.9% | 20.7% | 11.4% | 96.7% |

Score percentiles (1 / 5 / 25 / 50 / 75 / 95):

- gold: -11.255 / -10.430 / -3.455 / 5.749 / 8.901 / 10.552
- served_gold: -7.241 / -1.145 / 5.585 / 7.997 / 9.616 / 10.731
- best_wrong: -7.761 / -4.505 / 2.355 / 5.554 / 7.773 / 9.824
- served_wrong: -9.316 / -6.951 / -0.252 / 3.619 / 6.280 / 8.860
- off_topic: -11.028 / -10.995 / -10.832 / -10.465 / -9.671 / -3.293

## cosine similarity (BAAI/bge-small-en-v1.5, no re-ranker)

**Cut-off: 0.63**

| cut-off | correct answers kept | served correct kept | served wrong dropped | no passage when the answer is missing | off-topic: no passage |
|---|---|---|---|---|---|
| 0.56 | 95.2% | 100.0% | 0.6% | 0.3% | 46.7% |
| 0.6 | 90.0% | 99.9% | 2.0% | 1.0% | 70.0% |
| 0.62 | 86.9% | 99.5% | 3.3% | 1.8% | 86.7% |
| 0.63 ← | 85.4% | 99.3% | 4.1% | 2.2% | 86.7% |
| 0.66 | 79.6% | 98.0% | 7.9% | 4.7% | 93.3% |
| 0.7 | 72.1% | 95.3% | 17.0% | 10.5% | 96.7% |

Score percentiles (1 / 5 / 25 / 50 / 75 / 95):

- gold: 0.493 / 0.561 / 0.683 / 0.800 / 0.863 / 0.918
- served_gold: 0.639 / 0.702 / 0.796 / 0.846 / 0.882 / 0.924
- best_wrong: 0.603 / 0.664 / 0.752 / 0.803 / 0.855 / 0.903
- served_wrong: 0.576 / 0.639 / 0.724 / 0.772 / 0.825 / 0.883
- off_topic: 0.490 / 0.515 / 0.530 / 0.568 / 0.607 / 0.659

"no passage when the answer is missing": leave-one-out — the question's own answers are removed, and the best remaining candidate is below the cut-off. Other questions' answers can still be relevant, so this is a lower bound on how often the cut-off avoids serving unrelated passages.
