# SmolVLM2 vision encoder (ONNX Runtime)

This example runs the **SmolVLM2 vision encoder** with [ONNX Runtime](https://onnxruntime.ai/) (`ort`) instead of the Candle-based path in `examples/smol_vlm2/`. It loads an RGB image, preprocesses it to `pixel_values` `[1, 3, 384, 384]`, runs the exported ONNX model, and reads the `image_features` output as a `kornia_tensor::Tensor<f32, 3, _>`.

## Why ONNX instead of Candle?

Using ONNX Runtime can match **numerical parity with Python** `transformers` / PyTorch when you export the same subgraph and run with the same preprocessing. That makes it easier to validate Rust-side vision features against reference implementations before wiring a full multimodal pipeline.

## Exporting the vision encoder from Python

Export `model.model.vision_model` with a single input `pixel_values` and output `image_features` at opset 17 (adjust `model` / dtype to your checkpoint):

```python
import torch
from transformers import AutoModelForVision2Seq

model = AutoModelForVision2Seq.from_pretrained("HuggingFaceTB/SmolVLM2-256M-Video-Instruct")
model.eval()

vision = model.model.vision_model
dummy = torch.randn(1, 3, 384, 384, dtype=torch.float32)

torch.onnx.export(
    vision,
    (dummy,),
    "smolvlm2_vision_encoder.onnx",
    input_names=["pixel_values"],
    output_names=["image_features"],
    opset_version=17,
    dynamic_axes={
        "pixel_values": {0: "batch"},
        "image_features": {0: "batch"},
    },
)
```

## Run

Point `ORT_DYLIB_PATH` via `--ort-dylib-path` (same pattern as `examples/onnx`). Example:

```bash
cargo run -p smol_vlm2_onnx -- \
  --image-path path/to/image.jpg \
  --model-path smolvlm2_vision_encoder.onnx \
  --ort-dylib-path /path/to/onnxruntime/lib
```

## Planned extensions

- **Text decoder**: connect tokenizer + decoder ONNX (or Candle) to `image_features` for end-to-end VLM inference.
- **CUDA / TensorRT**: enable `ort` execution providers via `--features cuda` or `--features tensorrt` when builds and drivers are available.
- **Benchmarks**: evaluate on MMStar / CCBench-style suites once the full model path is available.
