# Bug report: hinglish-lunch-mein (offline)

Rubric: Exactly the listed rows are saved; nothing else.

## Turns (synthetic)

1. `lunch mein 2 roti aur dal khaya`

## Result

- failures: ['wrong_state']
- expected state: [('Dal Tadka', 1.0, 'lunch', 0), ('Plain Roti', 2.0, 'lunch', 0)]
- actual state: []
- expected tools: ['log_meal', 'get_progress']
- actual tools: []
- provider: ['unreported']

## Replay

```
cd backend
python -m evals.agent --mode offline --case hinglish-lunch-mein
```
