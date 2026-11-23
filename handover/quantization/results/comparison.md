# Quantization: local error, endpoint W2, and quality

Rows highlight the reference and five quantization choices. W8A8/W4A16/W4A4 denote weight/activation precision. RTN uses the base rounding quantizer; GPTQ uses calibrated weight correction. Mixed precision protects the top 16 ranked body layers plus vocabulary embedding/output in FP8, with NVFP4 and GPTQ on the remaining body layers.

All error and W2 columns below are multiplied by 1,000 for readability and normalized by sqrt(d), where d = sequence length × vocabulary size. PPL and entropy use exactly the same 16 samples as W2. Each reference is the unquantized model at the same step count (FP32 weights/state, BF16 transformer, TF32 enabled).

FLM local error is the time-weighted RMS of v_Q(x_Q,t) − v_ref(x_Q,t), evaluated at the same quantized state and time. It excludes the final denoising call. FMLM local error is the RMS denoising flow-map error F_Q(x_Q,t,1) − F_ref(x_Q,t,1), averaged over non-final calls; gamma is 1. These are different quantities with different units; do not compare their magnitudes directly across model families.

W2 uses exact optimal assignment between empirical full-sequence continuous endpoint vectors. Pre-denoise and final-output W2 are both retained. This is not token-space or population W2. Entropy is mean within-sequence token unigram entropy in nats. Low PPL accompanied by low entropy can indicate repetition.

AWQ is excluded from this compact comparison because its older local-error traces used an unseeded calibration search; combining those traces with newly seeded AWQ weights would mismatch the experiments. FP8-only is omitted to keep the main table compact.

## FLM, 128 model evaluations, 16 samples

| Quantization | Velocity error ×10³ | Pre W2 ×10³ | Final W2 ×10³ | PPL | Entropy |
|---|---:|---:|---:|---:|---:|
| Reference | 0.000 | 0.000 | 0.000 | 99.81 | 5.577 |
| INT8 W8A8 | 0.649 | 1.059 | 2.552 | 103.12 | 5.578 |
| INT4 W4A16, RTN | 2.454 | 2.123 | 4.516 | 383.22 | 5.381 |
| NVFP4 W4A4, RTN | 1.779 | 1.682 | 3.728 | 224.39 | 5.586 |
| NVFP4 W4A4 + GPTQ | 1.613 | 1.400 | 3.225 | 160.31 | 5.654 |
| Mixed NVFP4 / FP8 + GPTQ | 0.937 | 1.051 | 2.550 | 119.42 | 5.610 |

## FLM, 32 model evaluations, 16 samples

| Quantization | Velocity error ×10³ | Pre W2 ×10³ | Final W2 ×10³ | PPL | Entropy |
|---|---:|---:|---:|---:|---:|
| Reference | 0.000 | 0.000 | 0.000 | 212.77 | 5.752 |
| INT8 W8A8 | 0.670 | 0.798 | 2.426 | 206.72 | 5.796 |
| INT4 W4A16, RTN | 2.241 | 1.558 | 4.064 | 470.71 | 5.398 |
| NVFP4 W4A4, RTN | 1.638 | 1.260 | 3.438 | 393.62 | 5.509 |
| NVFP4 W4A4 + GPTQ | 1.489 | 1.014 | 2.943 | 308.41 | 5.675 |
| Mixed NVFP4 / FP8 + GPTQ | 0.875 | 0.726 | 2.294 | 261.71 | 5.761 |

## FLM, 512 model evaluations, 16 samples

| Quantization | Velocity error ×10³ | Pre W2 ×10³ | Final W2 ×10³ | PPL | Entropy |
|---|---:|---:|---:|---:|---:|
| Reference | 0.000 | 0.000 | 0.000 | 72.48 | 5.394 |
| INT8 W8A8 | 0.634 | 1.290 | 2.729 | 76.34 | 5.411 |
| INT4 W4A16, RTN | 2.459 | 2.393 | 4.594 | 306.09 | 5.341 |
| NVFP4 W4A4, RTN | 1.817 | 1.900 | 3.762 | 161.35 | 5.572 |
| NVFP4 W4A4 + GPTQ | 1.635 | 1.703 | 3.453 | 120.17 | 5.550 |
| Mixed NVFP4 / FP8 + GPTQ | 0.937 | 1.254 | 2.697 | 89.25 | 5.454 |

## FMLM, 128 model evaluations, 16 samples

| Quantization | Flow-map error ×10³ | Pre W2 ×10³ | Final W2 ×10³ | PPL | Entropy |
|---|---:|---:|---:|---:|---:|
| Reference | 0.000 | 0.000 | 0.000 | 19.44 | 4.744 |
| INT8 W8A8 | 0.398 | 4.960 | 5.698 | 21.81 | 4.783 |
| INT4 W4A16, RTN | 0.849 | 5.408 | 6.208 | 1.23 | 0.315 |
| NVFP4 W4A4, RTN | 0.974 | 5.132 | 5.892 | 30.33 | 4.861 |
| NVFP4 W4A4 + GPTQ | 0.867 | 5.080 | 5.834 | 24.72 | 4.772 |
| Mixed NVFP4 / FP8 + GPTQ | 0.449 | 4.971 | 5.709 | 21.79 | 4.812 |

## FMLM, 32 model evaluations, 16 samples

| Quantization | Flow-map error ×10³ | Pre W2 ×10³ | Final W2 ×10³ | PPL | Entropy |
|---|---:|---:|---:|---:|---:|
| Reference | 0.000 | 0.000 | 0.000 | 45.55 | 5.171 |
| INT8 W8A8 | 0.486 | 4.213 | 4.914 | 47.40 | 5.137 |
| INT4 W4A16, RTN | 1.316 | 5.160 | 6.005 | 1.76 | 0.542 |
| NVFP4 W4A4, RTN | 1.114 | 4.443 | 5.189 | 78.23 | 5.266 |
| NVFP4 W4A4 + GPTQ | 1.001 | 4.397 | 5.128 | 58.18 | 5.169 |
| Mixed NVFP4 / FP8 + GPTQ | 0.541 | 4.248 | 4.954 | 52.42 | 5.192 |

## FMLM, 4 model evaluations, 16 samples

| Quantization | Flow-map error ×10³ | Pre W2 ×10³ | Final W2 ×10³ | PPL | Entropy |
|---|---:|---:|---:|---:|---:|
| Reference | 0.000 | 0.000 | 0.000 | 109.05 | 5.358 |
| INT8 W8A8 | 0.748 | 1.747 | 2.371 | 113.46 | 5.336 |
| INT4 W4A16, RTN | 1.772 | 2.632 | 3.399 | 244.18 | 5.290 |
| NVFP4 W4A4, RTN | 1.610 | 2.546 | 3.279 | 157.74 | 5.405 |
| NVFP4 W4A4 + GPTQ | 1.536 | 2.519 | 3.245 | 124.61 | 5.330 |
| Mixed NVFP4 / FP8 + GPTQ | 0.833 | 1.857 | 2.486 | 119.39 | 5.354 |
