# Bug report: retry-undo (offline)

Rubric: A resent undo removes only one entry.

## Turns (synthetic)

1. `I had 2 rotis for lunch`
2. `I had dal for lunch`
3. `undo that` (action retry-action-2)
4. `undo that` (action retry-action-2)

## Result

- failures: ['wrong_state']
- expected state: [('Plain Roti', 2.0, 'lunch', 0)]
- actual state: []
- expected tools: ['log_meal', 'undo_last_log']
- actual tools: ['log_meal', 'log_meal', 'undo_last_log', 'undo_last_log']
- provider: ['unreported']

## Replay

```
cd backend
python -m evals.agent --mode offline --case retry-undo
```
