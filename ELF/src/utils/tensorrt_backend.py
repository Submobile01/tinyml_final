"""Optional, inference-only TensorRT velocity network with PyTorch decoding."""
import json
from pathlib import Path

import torch
from torch import nn

_LOGGER = None


def trt_logger(trt):
    global _LOGGER
    if _LOGGER is None:
        _LOGGER = trt.Logger(trt.Logger.WARNING)
    return _LOGGER


class TensorRTVelocity(nn.Module):
    """Fixed batch/sequence engine; execute on the caller's PyTorch CUDA stream."""

    def __init__(self, decoder, engine_path):
        super().__init__()
        import tensorrt as trt
        self.decoder = decoder
        self.text_encoder_dim = decoder.text_encoder_dim
        self.logger = trt_logger(trt)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not load TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.trt = trt
        self.stream = torch.cuda.Stream()
        self.eval()

    def forward(self, x, t, attention_mask=None, deterministic=True,
                self_cond_cfg_scale=None, decoder_step_active=None):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("TensorRT velocity execution requires inference_mode and eval")
        if decoder_step_active is not None:
            return self.decoder(x, t, attention_mask=attention_mask,
                deterministic=deterministic, self_cond_cfg_scale=self_cond_cfg_scale,
                decoder_step_active=decoder_step_active)
        if attention_mask is not None or not deterministic or self_cond_cfg_scale is None:
            raise ValueError("Engine supports unmasked deterministic self-conditioned inference only")
        inputs = dict(x=x.float().contiguous(), t=t.float().contiguous(),
                      guidance=self_cond_cfg_scale.float().contiguous())
        for name, value in inputs.items():
            expected = tuple(self.engine.get_tensor_shape(name))
            if not value.is_cuda or tuple(value.shape) != expected:
                raise ValueError(f"{name}: expected CUDA tensor {expected}, got {value.shape}")
            if self.engine.get_tensor_dtype(name) != self.trt.float32:
                raise RuntimeError(f"Unexpected input dtype for {name}")
            self.context.set_tensor_address(name, value.data_ptr())
        output = torch.empty(tuple(self.engine.get_tensor_shape("prediction")),
                             device=x.device, dtype=torch.float32)
        if self.engine.get_tensor_dtype("prediction") != self.trt.float32:
            raise RuntimeError("Engine output must be FP32 for latent updates")
        self.context.set_tensor_address("prediction", output.data_ptr())
        caller = torch.cuda.current_stream(x.device)
        self.stream.wait_stream(caller)
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        caller.wait_stream(self.stream)
        for value in inputs.values():
            value.record_stream(self.stream)
        output.record_stream(self.stream)
        return output, None


def build_engine(onnx_path, engine_path):
    """Preserve explicit graph precision, including FP32 nonquantized operations."""
    import tensorrt as trt
    logger = trt_logger(trt)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.builder_optimization_level = 3
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    Path(engine_path).write_bytes(bytes(serialized))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    inspector = engine.create_engine_inspector()
    detail = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    Path(engine_path).with_suffix(".layers.json").write_text(detail, encoding="utf-8")
    return json.loads(detail)
