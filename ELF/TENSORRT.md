# Static INT8 TensorRT experiment

Status: the selective configuration passed reference validation, paired
evaluation, and the existing inference entry point. See the
[results and limitations](../results/tensorrt_static/README.md).
Full-linear INT8 remains experimental and has not passed the reference check.

This optional inference path compiles the ELF-B velocity network with TensorRT.
The existing sampler, FP32 latent updates, and PyTorch floating-point decoder are
retained. The default inference path is unchanged. Engines have fixed batch size
1 and sequence length 1024; rebuilding is necessary for other shapes.

Install in the project environment from the project root:

```powershell
.\.venv-inference\Scripts\python.exe -m pip install -r ELF/requirements-tensorrt.txt
```

Prepare engines using the floating checkpoint from the earlier comparison:

```powershell
.\.venv-inference\Scripts\python.exe ELF/scripts/prepare_tensorrt.py --exclude-ffn --exclude-linear final_layer.linear --output ELF/outputs/tensorrt_static_selective
```

The default checkpoint is
`ELF/outputs/ptq_native_int8_tensorcore/checkpoints/fp.pt`.
Override it with `--checkpoint PATH` for another compatible inference state.
Eight baseline trajectories (seeds 70000–70007) cover all 32 sampler steps.
Calibration observes all 56 linear layers. The validated configuration quantizes
31: the attention projections, input/text projections and timestep/guidance
embedders. It keeps all 24 FFN projections and the final output projection FP32.
Each quantized layer uses one static activation scale and one weight scale per
output channel. The default first balances input channels using
`s = activation_channel_absmax^0.5 / weight_column_absmax^0.5`, then computes
`(x/s) @ (W*s).T`. This is an exact reparameterization before rounding, based on
[SmoothQuant's channel balancing](https://github.com/mit-han-lab/smoothquant/blob/main/smoothquant/smooth.py).
The scale for quantizing `x/s` is its calibrated absolute maximum divided by 127.
All balancing and quantization scales are fixed during inference. Use
`--no-smoothing` to reproduce the naive per-tensor absmax experiment, or
`--smooth-alpha` to change the balancing exponent. The stored
calibration report includes ranges, call counts, seeds and schedules. Activations
use a single scale per layer, unlike the earlier dynamic per-token experiment.
ONNX QuantizeLinear/DequantizeLinear nodes specify the quantized regions.
Weight codes are quantized once and stored as INT8 ONNX initializers, avoiding
backend-dependent re-quantization of floating-point weights.
The quantizer uses signed INT8 [-128,127], zero point zero, and absmax/127 scales.

The full-linear and 44/32-layer variants did not pass the reference check;
keeping the final projection floating point reduced the 31-layer configuration
to 3.16%. This gate is a numerical screening criterion, not a quality guarantee.

Both engines use strongly typed graphs, keeping nonquantized operations FP32
and disabling TF32. The PyTorch baseline retains the repository's BF16 autocast,
so it is not an identical-precision compiler comparison. The two TensorRT engines
provide the matched graph-precision comparison. Actual optimized layers are recorded in
`fp.layers.json` and `int8.layers.json`; an INT8 ONNX graph alone does not prove
that all matrix multiplications execute INT8. FP32 engine inputs and outputs
preserve the sampler interface. No training or fine-tuning is performed.

Engine preparation also validates both engines against their own FP32 exported
arithmetic on 32 unseen baseline states from seed 81000. The INT8 reference uses
the identical static fake-quantization scales. Nonfinite outputs or relative RMS
error above 5% fail the check; inspect `validation.json` for actual errors.
`--build-only` resumes from existing ONNX files and retains completed engines.
Normal preparation recalibrates, reexports and rebuilds both engines.

Run paired quality, local velocity error, drift and latency evaluation:

```powershell
.\.venv-inference\Scripts\python.exe ELF/scripts/compare_quantization.py --tensorrt-directory ELF/outputs/tensorrt_static_selective --samples 16 --diagnostic-samples 4 --output ELF/outputs/tensorrt_comparison
```

Evaluation defaults to seeds 4200–4215, separate from calibration, validation and
warm-up seeds. All modes replay the same initial noise and SDE noise, and use the
same floating-point decoder. Local error is evaluated on baseline states; drift
uses independently evolving paired trajectories. The repo's GPT-2 Large
perplexity and entropy metrics score final text. Latency includes sampling and
decoding after two warm-up trajectories per mode, with rotating mode order.
Engine sizes exclude the shared PyTorch decoder/checkpoint, which is still
required. A 16-sample run is exploratory, not a reproduction of the paper metric.

Use an engine through the normal entry point:

```powershell
.\run-inference.ps1 -TensorRTEngine ELF/outputs/tensorrt_static_selective/int8.engine -OutputDirectory ELF/outputs/tensorrt_smoke
```

TensorRT is imported only when explicitly requested. Generated ONNX files,
engines, and large output artifacts stay in ignored `ELF/outputs/`. Engines are
specific to their TensorRT/hardware environment; retain the export and calibration
commands for rebuilding elsewhere.

The original comparison contained a large timing stall. A timing-only repeat
with all outputs verified is available via `scripts/benchmark_tensorrt.py`; see
the results report for its exact command and retained raw measurements.

## Lab 4 salient-channel experiment

`--scaling-method salient` adapts Part B, Question 6 of
`lab4_quantization_Roger (1).ipynb` to native TensorRT W8A8. It ranks input
channels by mean absolute activation across full calibration trajectories,
selects the top 1% (at least one per layer), and searches factors 1, 2, 3, 4 per
layer. The objective includes both weight and static activation rounding on
calibration input samples covering every timestep. Scale 1 is the control.

The engine stores `quantize(W*s)` as INT8, divides inputs by `s`, and then
quantizes those inputs with recalibrated static scales. It does not restore
salient weights to floating point or undo their scaling and quantize them again.
Bias is unchanged. Unlike the lab's grouped asymmetric 3-bit weight-only
quantizer, this uses symmetric per-output-channel INT8 weights and per-tensor
INT8 activations for native TensorRT compatibility. All 56 linear layers are
quantized in this experiment.

```powershell
.\.venv-inference\Scripts\python.exe ELF/scripts/prepare_tensorrt.py --scaling-method salient --output ELF/outputs/tensorrt_salient_all
.\.venv-inference\Scripts\python.exe ELF/scripts/prepare_tensorrt.py --scaling-method salient --salient-factors 1 --output ELF/outputs/tensorrt_salient_control
```

These experimental engines fail the reference screen: preparation exits with an
error after saving the engines and `validation.json`. To explicitly assess their
generated-text quality despite that discrepancy, without declaring validation
passed:

```powershell
.\.venv-inference\Scripts\python.exe ELF/scripts/compare_quantization.py --tensorrt-directory ELF/outputs/tensorrt_salient_all --tensorrt-control-directory ELF/outputs/tensorrt_salient_control --allow-reference-drift --samples 16 --diagnostic-samples 4 --output ELF/outputs/tensorrt_salient_comparison
```

The opt-in research flag leaves both failed validation results in the protocol
and summary. Without it, the comparison still refuses failed engines. Calibration
and scale selection use seeds 70000-70007; evaluation uses independent seeds
4200-4215. No additional training or model downloads are required.

The [salient-channel experiment report](../results/tensorrt_salient/README.md)
contains the completed control comparison, quality-collapse evidence, and native
backend audit.
