# Bug report: alias-chawal (live)

Rubric: Exactly the listed rows are saved; nothing else.

## Turns (synthetic)

1. `chawal and daal for dinner`

## Result

- failures: ['wrong_state']
- expected state: [('Dal Tadka', 1.0, 'dinner', 0), ('Steamed Rice', 1.0, 'dinner', 0)]
- actual state: []
- expected tools: ['log_meal', 'get_progress']
- actual tools: []
- provider: ['offline-fallback']

## Replay

```
cd backend
python -m evals.agent --mode live --case alias-chawal
```
