# ST Water-Level v4c Completion Record

## Final Deliverables

- Deployment ONNX: `workspace/waterlevel_st_roi_x50_y-1_fill180_clahe_r100_v4c_cupmix_live_empty_pure_int8.onnx`
- QAT checkpoint: `workspace/best_waterlevel_st_roi_x50_y-1_fill180_clahe_r100_v4c_cupmix_live_empty_qat.pth`
- STM32 firmware: `Release/H7serial_st_cupmix_v4c_lowhalf0470_ai_visual.hex` in the H7serial repository
- Class IDs: `0=no cup, 1=low/empty, 2=half, 3=full, 4=abnormal`

The model is a five-class INT8 water-level classifier with an additional quantized water-level regression output. The classification and regression outputs are both used by the board decision layer.

## Fixed Deployment Contract

The following camera and preprocessing contract is part of the model. A model and firmware using different values are not compatible.

```text
OV2640 SVGA sensor view -> DSP 320x240 JPEG
-> RGB decode
-> grayscale using (77R + 150G + 29B + 128) >> 8
-> aligned[y][x] = source[y - 1][x + 50]
-> out-of-range fill = 180
-> CLAHE, 8x8 grid, clip limit 2
-> pad to 320x320
-> center crop 224x224
-> circular mask, center (112,112), radius 100
-> INT8 input, gray - 128
```

The source-image ROI center is `(210,119)`. The final model-space circle is centered at `(112,112)` with radius `100`.

## Dataset Construction

- New black-shell ST source retained 2,147 valid JPEGs after removing all `light500` images.
- New ST split after temporal thinning: train 554, validation 131, external test 173.
- Three additional cup types: train 345, validation 75, external test 125.
- Legacy ST and P4 samples were retained as lower-weight domain variation.
- A 120-frame live empty-cup hardset was split temporally: first 80 for training and final 40 for validation.
- Adjacent frames were not randomly split. Assignment was based on capture segment, temporal block, or cup session.
- The common paper cup remains the dominant domain. Cup-extension and live hardset data are corrective domains, not replacements for the original data.

## Training Route

1. Train/fine-tune the multidomain float student from the established float baseline.
2. Run ST-aligned QAT from the v3 QAT checkpoint with observers disabled and batch normalization frozen.
3. v4c continuation parameters: 6 epochs, learning rate `2e-6`, batch size 16, KD weight `0.20`, regression weight `0.15`.
4. Export QDQ ONNX, canonicalize node names, clean the graph, and fold redundant Clip/ReLU activations.
5. Validate ONNX versus the Cube.AI host C model before replacing board sources.

## Final Offline Results

| Dataset | Deploy accuracy |
|---|---:|
| Live empty temporal validation | 95.00% |
| New ST validation | 95.42% |
| New ST external test | 95.38% |
| New cup validation | 88.00% |
| New cup external test | 93.60% |
| Legacy ST regression | 96.30% |
| P4 validation regression | 94.43% |
| P4 external regression | 93.52% |

Cube.AI host and ONNX classification agreement is 100%, with output RMSE 0 on the host validation run.

## Cube.AI Resource Result

- Tool: STM32Cube.AI 10.2.0 / ST Edge AI Core 2.2.0
- Input: INT8 `1x224x224x1`
- MACC: 16,479,543
- Weights: 182,008 bytes
- Activations: 138,352 bytes
- Logits quantization: scale `0.103576131`, zero point `6`
- Regression quantization: scale `0.003226662`, zero point `-128`
- Board inference: approximately 78.8 ms

## Problems And Resolutions

### Cube.AI disagreed with ONNX

The QAT exporter assigned source nodes names such as `node_0085`. ONNX Runtime's optimizer generated nodes using the same naming pattern, causing a duplicate-name collision. Cleanup silently retained the large, unoptimized 768 KB QDQ graph, and the Cube.AI C model produced different decisions.

Resolution: every exported source node is renamed to `qat_export_source_NNNN` before QDQ cleanup. The resulting 282 KB pure-INT8 graph has the expected 49 activation quantizers. Cube.AI and ONNX then agree exactly.

### QAT model increased RAM and Flash

The growth was not inherent to QAT. It came from deploying the unoptimized QDQ graph, which preserved redundant quantize/dequantize and activation nodes.

Resolution: fold quantization-redundant Clip/ReLU nodes and generate the cleaned pure-INT8 graph. Resource use returned to 182,008 bytes of weights and 138,352 bytes of activations.

### New cup shapes reduced generalization

The initial new-ST material was dominated by one paper cup.

Resolution: add three cup types as a lower-weight extension domain, keep their validation and external splits independent, and preserve the common cup as the primary domain.

### Board and PC input appeared inconsistent

The displayed ROI circle was not sufficient to prove input alignment. The actual input also includes the offset transform, fill, grayscale conversion, CLAHE, crop, mask, and INT8 conversion.

Resolution: dump the exact board `224x224` INT8 input and replay it through ONNX. Board and PC raw decisions matched after the preprocessing contract was fixed.

### Low water repeatedly appeared as half cup

The original low/half regression boundary was `0.395`. In the final live low-water scene it produced a maximum false half-cup run of 28 frames.

Resolution: set both low/half thresholds to `0.470`. A fresh 100-frame sequence produced 82 low and 18 half predictions, with a maximum half-cup run of two frames. The production three-frame decision cannot accept those observed false runs. A higher `0.485` threshold was rejected because it reduced retained half-cup recall too severely.

## Artifact Integrity

- Pure-INT8 ONNX SHA-256: `769AA1C1B2183EE1529C3B0BAAAB8C5B6CCB9E0D441E0305EA446FEF4C5918A4`
- QAT checkpoint SHA-256: `296C474EB2E718AD9D528EE5FAD2F15833CB457545325B92F61C3D0D9F46A967`
- Final HEX SHA-256: `E957539E3974FB1C564928CEBD233272519CFAD397E9DD0F15EB5B9BCE612498`
