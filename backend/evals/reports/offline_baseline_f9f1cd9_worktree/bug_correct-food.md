# Bug report: correct-food (offline)

Rubric: Swap the food, keep servings.

## Turns (synthetic)

1. `I had 2 rotis for lunch`
2. `replace the roti with jeera rice`

## Result

- failures: ['wrong_state']
- expected state: [('Jeera Rice', 2.0, 'lunch', 0)]
- actual state: [('Plain Roti', 2.0, 'lunch', 0)]
- expected tools: ['log_meal', 'correct_log']
- actual tools: ['log_meal']
- provider: ['unreported']

## Replay

```
cd backend
python -m evals.agent --mode offline --case correct-food
```
