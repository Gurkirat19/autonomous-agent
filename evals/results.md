# Evaluation (groq/openai/gpt-oss-120b, 7 runs)

| metric | value |
|---|---|
| runs completed / crashed | 7 / 0 |
| task success rate (solvable goals, completed runs) | 100% |
| precision (agent says success and it is true) | 100% |
| recall (true successes the agent reported) | 100% |
| TP / FP / FN / TN | 6 / 0 / 0 / 1 |
| average steps | 4.4 |
| average seconds | 33 |

| case | runs | passed | agent said success |
|---|---|---|---|
| palindrome | 1 | 1 | 1 |
| primes | 1 | 1 | 1 |
| factorial | 1 | 1 | 1 |
| fizzbuzz | 1 | 1 | 1 |
| wordcount | 1 | 1 | 1 |
| temps | 1 | 1 | 1 |
| impossible | 1 | 0 | 0 |
