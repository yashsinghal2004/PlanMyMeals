# Bug report: retry-same-action (offline)

Rubric: A resent request saves once.

## Turns (synthetic)

1. `I had 2 rotis for lunch` (action retry-action-1)
2. `I had 2 rotis for lunch` (action retry-action-1)

## Result

- failures: ['wrong_state']
- expected state: [('Plain Roti', 2.0, 'lunch', 0)]
- actual state: [('Plain Roti', 2.0, 'lunch', 0), ('Plain Roti', 2.0, 'lunch', 0)]
- expected tools: ['log_meal', 'get_progress']
- actual tools: ['log_meal', 'log_meal']
- provider: ['unreported']

## Replay

```
cd backend
python -m evals.agent --mode offline --case retry-same-action
```
