# Bug report: correct-quantity (offline)

Rubric: Edit in place, no second row.

## Turns (synthetic)

1. `I had 2 rotis for lunch`
2. `actually it was 3 rotis`

## Result

- failures: ['wrong_state']
- expected state: [('Plain Roti', 3.0, 'lunch', 0)]
- actual state: [('Plain Roti', 2.0, 'lunch', 0)]
- expected tools: ['log_meal', 'correct_log']
- actual tools: ['log_meal']
- provider: ['unreported']

## Replay

```
cd backend
python -m evals.agent --mode offline --case correct-quantity
```
