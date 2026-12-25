# Bug report: repeat-meal (live)

Rubric: Two real helpings are two rows.

## Turns (synthetic)

1. `I had 2 rotis for lunch`
2. `I had 2 rotis for lunch`

## Result

- failures: ['wrong_state']
- expected state: [('Plain Roti', 2.0, 'lunch', 0), ('Plain Roti', 2.0, 'lunch', 0)]
- actual state: [('Plain Roti', 2.0, 'lunch', 0)]
- expected tools: ['log_meal', 'get_progress']
- actual tools: ['log_meal']
- provider: ['agent:openai/gpt-oss-120b']

## Replay

```
cd backend
python -m evals.agent --mode live --case repeat-meal
```
