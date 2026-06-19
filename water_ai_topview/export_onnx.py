# -*- coding: utf-8 -*-
"""
Legacy PyTorch ONNX export script.

This file belongs to the old WaterCNN pipeline and is kept only for reference.
The current project direction is TensorFlow/Keras teacher-student distillation
with a MobileNetV3Small student and pure float32 export for ST Edge AI.

NOTE:
- This file is part of the legacy pipeline and is not aligned with the current
  V2-teacher / V3-student distillation workflow.
- Do not use it for the new deployment path unless it is explicitly rewritten.
"""

import torch
import onnx
from train import WaterCNN

MODEL_PTH = "models/water_cnn_final.pth"
MODEL_ONNX = "models/water_cnn_final.onnx"
SIZE = 224


def export():
    model = WaterCNN()
    model.load_state_dict(torch.load(MODEL_PTH, map_location="cpu"))
    model.eval()
    dummy = torch.randn(1, 1, SIZE, SIZE)
    torch.onnx.export(
        model,
        dummy,
        MODEL_ONNX,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        keep_initializers_as_inputs=False,
        input_names=["input"],
        output_names=["output"],
    )
    onnx.checker.check_model(onnx.load(MODEL_ONNX))
    print(f"ONNX 导出成功: {MODEL_ONNX}")


if __name__ == "__main__":
    export()
