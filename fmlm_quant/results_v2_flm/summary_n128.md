Vocab embedding: nvfp4; 128 samples per seed. Deltas are paired with the BF16 run of the same seed.

| variant | steps | seeds | Gen PPL mean | sd | paired delta vs BF16 | sd | entropy | entropy delta vs BF16 | BF16-equivalent steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 128 | 1 | 105.6 | - | 0.0 | - | 5.594 | 0.000 | - |
| GPTQ-orig | 128 | 1 | 174.3 | - | 68.7 | - | 5.685 | 0.091 | - |
| DC+AWQ3+SYM | 128 | 1 | 150.1 | - | 44.5 | - | 5.652 | 0.058 | - |
| DC+AWQ3+SYM+BC | 128 | 1 | 128.8 | - | 23.2 | - | 5.585 | -0.009 | - |
| DC+AWQ3+BR16+SYM | 128 | 1 | 264.6 | - | 159.0 | - | 5.414 | -0.180 | - |
