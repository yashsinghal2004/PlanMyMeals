# Bug report: hinglish-do-roti (offline)

Rubric: 'do' = 2.

## Turns (synthetic)

1. `maine do roti khayi`

## Result

- failures: ['wrong_state']
- expected state: [('Plain Roti', 2.0, 'lunch', 0)]
- actual state: []
- expected tools: ['log_meal', 'get_progress']
- actual tools: []
- provider: ['unreported']

## Replay

```
cd backend
python -m evals.agent --mode offline --case hinglish-do-roti
```
