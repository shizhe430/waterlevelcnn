# -*- coding: utf-8 -*-
"""
导出用于 CubeAI / ST Edge AI 结构兼容性测试的 MobileNetV3-Small ONNX。

说明：
- 这是“纯浮点结构测试版”，不做外部量化，交给 ST Edge AI 做 PTQ 更稳。
- 输入固定为 96x96 单通道灰度图。
- 输出固定为 5 分类。
- 导出采用静态输入名 input，便于后续 ST.AI / CubeAI 对接。
"""

import os

import onnx
import tensorflow as tf
import tf2onnx

OUTPUT_PATH = "mobilenetv3_small_float.onnx"
INPUT_SHAPE = (96, 96, 1)
NUM_CLASSES = 5
FORBIDDEN_OPS = {"QuantizeLinear", "DequantizeLinear"}


def build_model():
    base_model = tf.keras.applications.MobileNetV3Small(
        input_shape=INPUT_SHAPE,
        include_top=False,
        weights=None,
        pooling="avg",
        minimalistic=True,
    )
    x = base_model.output
    output = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="class_head")(x)
    model = tf.keras.Model(inputs=base_model.input, outputs=output, name="mobilenetv3_small_stock")
    return model


def export_onnx(model, output_path=OUTPUT_PATH):
    spec = (tf.TensorSpec((1, *INPUT_SHAPE), tf.float32, name="input"),)
    onnx_model, _ = tf2onnx.convert.from_keras(
        model,
        input_signature=spec,
        opset=13,
        output_path=output_path,
    )
    print(f"ONNX 导出成功: {os.path.abspath(output_path)}")
    return onnx_model


def validate_float32_onnx(onnx_path):
    model = onnx.load(onnx_path)
    node_types = [node.op_type for node in model.graph.node]
    found = sorted(set(node_types) & FORBIDDEN_OPS)
    if found:
        raise RuntimeError(
            f"检测到不应出现在纯浮点导出中的节点: {found}. 请检查导出链路是否引入了量化图。"
        )
    print("ONNX 检查通过：未发现 QuantizeLinear / DequantizeLinear 节点。")


def main():
    model = build_model()
    model.summary()
    export_onnx(model, OUTPUT_PATH)
    validate_float32_onnx(OUTPUT_PATH)


if __name__ == "__main__":
    main()
