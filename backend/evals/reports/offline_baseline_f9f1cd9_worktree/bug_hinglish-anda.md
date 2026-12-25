# Bug report: hinglish-anda (offline)

Rubric: 'ek anda' = 1 egg.

## Turns (synthetic)

1. `breakfast mein ek anda khaya`

## Result

- failures: ['wrong_state']
- expected state: [('Boiled Egg', 1.0, 'breakfast', 0)]
- actual state: []
- expected tools: ['log_meal', 'get_progress']
- actual tools: []
- provider: ['unreported']

## Replay

```
cd backend
python -m evals.agent --mode offline --case hinglish-anda
```
