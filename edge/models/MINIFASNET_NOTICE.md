# MiniFASNetV2 model notice

`minifasnet_v2_2.7_80x80.onnx` was converted from Minivision's
`2.7_80x80_MiniFASNetV2.pth` pretrained model in the
`minivision-ai/Silent-Face-Anti-Spoofing` project.

- Upstream: https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
- Copyright: 2020 Minivision
- License: Apache License 2.0, included in `MINIFASNET_LICENSE.txt`
- Input: one BGR face patch, float32 `[1, 3, 80, 80]`, values in `[0, 255]`
- Output: three logits; class index 1 is the bona fide/live class
- Crop scale: 2.7 times the detected face box
- ONNX opset: 9
- SHA-256: `f7383ec63c9c8546fde4c5bd258640796961ff939d6f5e3453486ed0d2ac9996`

The ONNX graph is an object-form conversion of the upstream weight and has not
been retrained. Camera and scene domain differences require device-level
validation before enforcing a final threshold.
