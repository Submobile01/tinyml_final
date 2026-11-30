Vocab embedding: bf16; 1024 samples per seed. Deltas are paired with the BF16 run of the same seed.

| variant | steps | seeds | Gen PPL mean | sd | paired delta vs BF16 | sd | entropy | entropy delta vs BF16 | BF16-equivalent steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 32 | 1 | 245.4 | - | 0.0 | - | 5.714 | 0.000 | 32.00 |
| BF16 | 64 | 1 | 150.7 | - | 0.0 | - | 5.685 | 0.000 | 64.00 |
| BF16 | 128 | 3 | 104.8 | 0.7 | 0.0 | 0.0 | 5.592 | 0.000 | 128.00 |
| GPTQ-orig | 128 | 1 | 173.3 | - | 67.8 | - | 5.678 | 0.084 | 52.48 |
| DC+AWQ3+SYM | 128 | 1 | 146.4 | - | 40.9 | - | 5.653 | 0.059 | 67.64 |
| DC+AWQ3+SYM+BC | 128 | 1 | 122.4 | - | 16.9 | - | 5.583 | -0.011 | 95.21 |
| GPTQ-orig+BC | 128 | 1 | 140.1 | - | 34.6 | - | 5.605 | 0.011 | 73.59 |
