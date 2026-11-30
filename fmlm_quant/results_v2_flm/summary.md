Vocab embedding: nvfp4; 1024 samples per seed. Deltas are paired with the BF16 run of the same seed.

| variant | steps | seeds | Gen PPL mean | sd | paired delta vs BF16 | sd | entropy | entropy delta vs BF16 | BF16-equivalent steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 32 | 1 | 243.8 | - | 0.0 | - | 5.720 | 0.000 | 32.00 |
| BF16 | 128 | 1 | 105.0 | - | 0.0 | - | 5.593 | 0.000 | 128.00 |
| EMB-only | 128 | 1 | 110.1 | - | 5.1 | - | 5.603 | 0.010 | 118.42 |
| GPTQ-orig | 32 | 1 | 359.3 | - | 115.5 | - | 5.730 | 0.011 | - |
| GPTQ-orig | 128 | 1 | 174.4 | - | 69.4 | - | 5.681 | 0.089 | 55.54 |
| DC+AWQ3+SYM | 32 | 1 | 298.9 | - | 55.1 | - | 5.787 | 0.068 | - |
| DC+AWQ3+SYM | 128 | 1 | 151.5 | - | 46.5 | - | 5.653 | 0.061 | 70.05 |
| DC+AWQ3+SYM+BC | 32 | 1 | 245.9 | - | 2.1 | - | 5.745 | 0.026 | - |
| DC+AWQ3+SYM+BC | 128 | 1 | 128.3 | - | 23.3 | - | 5.583 | -0.009 | 92.01 |
