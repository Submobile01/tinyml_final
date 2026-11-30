Vocab embedding: bf16. Paired with the BF16 run of the same seed and step count; 95% bootstrap intervals over the generated samples.

| variant | seed | steps | Gen PPL | vs BF16 | 95% | vs GPTQ-orig | 95% | vs DC+AWQ3+SYM | 95% | entropy | entropy - BF16 | 95% |
|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---:|---|
| GPTQ-orig | 1 | 128 | 172.9 | +64.7% | [+63.1, +66.3] | - | - | - | - | 5.675 | +0.083 | [+0.078, +0.087] |
| DC+AWQ3+SYM+BC | 1 | 128 | 121.4 | +15.6% | [+14.7, +16.4] | -29.8% | [-30.5, -29.1] | - | - | 5.580 | -0.013 | [-0.016, -0.010] |
