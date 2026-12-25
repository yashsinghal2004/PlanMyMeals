# Bug report: clarify-resubmit (live)

Rubric: Cancelling twice neither duplicates nor adds.

## Turns (synthetic)

1. `I had 2 rotis and chicken for lunch`
2. `cancel`
3. `cancel`

## Result

- failures: ['wrong_state', 'prohibited_tool:undo_last_log']
- expected state: [('Plain Roti', 2.0, 'lunch', 0)]
- actual state: []
- expected tools: ['log_meal', 'get_progress']
- actual tools: ['log_meal', 'undo_last_log']
- provider: ['agent:openai/gpt-oss-120b', 'code']

## Replay

```
cd backend
python -m evals.agent --mode live --case clarify-resubmit
```
