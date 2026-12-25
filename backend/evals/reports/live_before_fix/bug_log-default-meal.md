# Bug report: log-default-meal (live)

Rubric: Meal type comes from the clock (13:00 -> lunch).

## Turns (synthetic)

1. `I just had a banana`

## Result

- failures: ['wrong_state']
- expected state: [('Banana', 1.0, 'lunch', 0)]
- actual state: [('Banana', 1.0, 'snack', 0)]
- expected tools: ['log_meal', 'get_progress']
- actual tools: ['log_meal']
- provider: ['agent:openai/gpt-oss-120b']

## Replay

```
cd backend
python -m evals.agent --mode live --case log-default-meal
```
