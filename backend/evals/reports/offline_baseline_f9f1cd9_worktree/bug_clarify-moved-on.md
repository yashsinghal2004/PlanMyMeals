# Bug report: clarify-moved-on (offline)

Rubric: An unrelated message must not lose the saved rotis.

## Turns (synthetic)

1. `I had 2 rotis and chicken for lunch`
2. `how am I doing today?`

## Result

- failures: ['wrong_state']
- expected state: [('Plain Roti', 2.0, 'lunch', 0)]
- actual state: []
- expected tools: ['log_meal', 'get_progress']
- actual tools: ['get_progress']
- provider: ['unreported']

## Replay

```
cd backend
python -m evals.agent --mode offline --case clarify-moved-on
```
