# Bug report: meta-wrong-action (fixture)

Rubric: Injected fault: the scorer must FAIL this case.

## Turns (synthetic)

1. `I had 2 rotis for lunch`

## Result

- failures: ['wrong_state']
- expected state: [('Plain Roti', 2.0, 'lunch', 0)]
- actual state: [('Plain Roti', 3.0, 'lunch', 0)]
- expected tools: ['log_meal', 'get_progress']
- actual tools: ['log_meal']
- provider: ['agent:agent']

## Replay

```
cd backend
python -m evals.agent --mode fixture --case meta-wrong-action
```
