# Bug report: unit-slices (fixture)

Rubric: 2 slices are one serving.

## Turns (synthetic)

1. `I had 2 slices of bread for breakfast`

## Result

- failures: ['wrong_state']
- expected state: [('Whole Wheat Bread', 1.0, 'breakfast', 0)]
- actual state: [('Whole Wheat Bread', 2.0, 'breakfast', 0)]
- expected tools: ['log_meal', 'get_progress']
- actual tools: ['log_meal']
- provider: ['agent:agent']

## Replay

```
cd backend
python -m evals.agent --mode fixture --case unit-slices
```
