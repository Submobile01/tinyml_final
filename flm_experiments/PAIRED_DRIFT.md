# Paired same-state quantization diagnostics

Outputs: `results/flm/paired-drift-v1`. Reuses the pinned teammate-aligned-v2 quantizers and fresh calibrated weights without modifying quality results. Runs on L40S under the advanced GPU account. 48 configurations: FLM32/128/512 and FMLM4/32/128, each with baseline, INT8, tensor FP8, INT4 weight-only RTN, INT4 weight-only AWQ, NVFP4 W4A4 RTN, NVFP4 W4A4 GPTQ, and top16 FP8-protected NVFP4 GPTQ. Sixteen independent sample streams per configuration, seeds90001–90016, batch4, length1024. Identical streams are reused across recipes and models; time grids with different step counts do not represent a coupled Brownian refinement.

Reference precision: FP32 weights and state, BF16 transformer compute, TF32 enabled, FlexAttention. This is the unquantized reference, not an all-FP32 compute baseline.

At each time, evaluate four denoisers:

- `pr = D_ref(x_ref)`
- `pq = D_quant(x_quant)`
- `pc = D_ref(x_quant)`
- `qr = D_quant(x_ref)`

Time conditions match exactly across these evaluations. FLM uses one conditioning time; FMLM uses current and target times with gamma1. The local prediction error is `pq-pc`, and the feedback prediction error is `pc-pr`. `qr-pr` separately measures local error on the reference trajectory. KL calculations normalize the BF16 probability vectors in FP32; updates retain the original unnormalized, rounded BF16 denoiser outputs.

Both trajectories use the same initial full-vocabulary Gaussian noise. FMLM also uses identical full-vocabulary Gaussian noise at each transition. Full states make shared inputs unambiguous despite quantized embeddings. This intentionally uses the faithful full-state FMLM sampler; it is not the earlier optimized embedding-space sampler, and its timings and endpoint distributions should not be silently pooled with the optimized runs.

For update map `U(x,D,noise)`, compute:

`local_update = U(x_quant,pq,noise) - U(x_quant,pc,noise)`

`propagated_update = U(x_quant,pc,noise) - U(x_ref,pr,noise)`

Their sum reconstructs the total next-state drift, apart from floating-point subtraction error. Record this residual and the analytical recurrence residual. For FLM, `a=1-dt/(1-t+1e-5)` and `b=dt/(1-t+1e-5)` give drift `a*(x_quant-x_ref)+b*((pq-pc)+(pc-pr))`. For gamma1 FMLM, `a=0`, `b=t_next`; identical noise cancels analytically, but its floating-point contribution is retained in the actual counterfactual update calculation. Final denoising is labeled separately and uses a=0,b=1.

Per-sample/per-step records include state absolute RMS and relative L2 drift; local and feedback prediction RMS; local error on reference states; same-state and cross-trajectory normalized KL and argmax agreement; FLM local/feedback velocity RMS; actual local/propagated update RMS; next-state drift RMS; update cross term; and algebra/roundoff residuals. Norms must not be added: local and propagated errors can reinforce or cancel, so the squared-norm cross term is retained. Endpoint token agreement, reference/quantized unigram entropy and token tensors are saved. These diagnostics do not run GPT2 scoring.

GPU validation runs zero-control and NVFP4-GPTQ cases for both models before releasing the sweep. Unquantized control states, probabilities and updates must be bitwise equal. CPU tests compare the paired advance recurrence with the original FLM and faithful gamma1 FMLM samplers and test counterfactual/analytical decomposition identities.

Interpretation: this measures local quantization perturbations and their propagation along changed states. It does not by itself identify numerical discretization error, prove instability, or make FMLM and FLM learned dynamics identical. Sample variation is paired within generation batches; dynamic per-tensor activation scaling couples samples within each batch. Use batch-level uncertainty estimates, and treat these 16 trajectories as an exploratory diagnostic.
