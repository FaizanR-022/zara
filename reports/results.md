# Evaluation results

- **baseline**: model `qwen2.5:3b`, 25 simulated conversations
- **finetuned**: model `zanjeer`, 25 simulated conversations

## Online: simulated customers

| Metric | baseline | finetuned | Target |
|---|---|---|---|
| Task success | 32.0% | 48.0% | ≥ 80% |
| Slot accuracy (final order) | 70.9% | 65.3% | ≥ 85% |
| Tool-call accuracy (valid calls) | 92.8% | 97.5% | ≥ 85% |
| Episodes with a blocked rule violation | 56.0% | 20.0% | 0% |
| Orders placed without confirmation | 0 | 1 | 0 |
| Deal rate (feasible scenarios) | 72.7% | 63.6% | > baseline |
| Held the floor (infeasible scenarios) | 66.7% | 100.0% | 100% |
| Final price / seller target | 1.01 | 1.03 | > baseline |
| Average discount given (%) | 4.52 | 2.98 |  |
| Customer turns to a placed order | 7.56 | 6.07 | < baseline |
| Malformed outputs per episode | 0.00 | 0.16 |  |
| Episodes that crashed | 0.0% | 0.0% |  |

## Offline: teacher-forced next step on the test split

| Metric | baseline | finetuned |
|---|---|---|
| Next-action accuracy | 59.2% | 75.5% |
| Correct tool chosen | 46.7% | 73.3% |
| Correct tool with correct arguments | 43.3% | 70.0% |
| update_order slot accuracy | 100.0% | 100.0% |
| Replies when a reply was due | 79.0% | 79.0% |
| Unparsable tool calls | 0.0% | 0.0% |
| Premature place_order calls | 1 | 0 |

## Task success by persona

| Persona | baseline | finetuned |
|---|---|---|
| changes_mind | 0.0% | 33.3% |
| hard_bargainer | 27.3% | 45.5% |
| standard | 66.7% | 66.7% |
| unsure | 20.0% | 40.0% |
