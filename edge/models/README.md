# Edge models

| File | Use | SHA-256 |
| --- | --- | --- |
| `deploy.prototxt` | OpenCV SSD architecture | `dcd661dc48fc9de0a341db1f666a2164ea63a67265c7f779bc12d6b3f2fa67e9` |
| `minifasnet_v2_2.7_80x80.onnx` | PAD, fixed batch | `f7383ec63c9c8546fde4c5bd258640796961ff939d6f5e3453486ed0d2ac9996` |
| `minifasnet_v2_2.7_80x80_dynamic.onnx` | PAD, dynamic batch | `d29fc40e61bce9987d2819d6c48e86d5cf06d394891e276be1685e45d5a215f7` |
| `ultron_kws.onnx` | Local wake-word detector | `c53e0668cea06596f461304d186a9a2fd6d6823a03eb37b136be42ec8abd8a8c` |

Download the SSD weight separately with `python tools/fetch_face_detector.py`.
Expected SHA-256: `2a56a11a57a4a295956b0660b4a3d76bbdca2206c4961cea8efe7d95c7cb2f2d`.
Generated Caffe weights and device-specific TensorRT engines are ignored by Git.

KWS metadata is in `ultron_kws.json`; recorded validation values describe that training split only. MiniFASNet provenance and input format are in [MINIFASNET_NOTICE.md](MINIFASNET_NOTICE.md); retain [MINIFASNET_LICENSE.txt](MINIFASNET_LICENSE.txt). Generate TensorRT engines for the target device with `edge/build_pad_engine.py`.

The Edge kiosk uses OpenCV's ResNet-10 SSD face detector through the OpenCV DNN module.

- `deploy.prototxt`
  - Source: `opencv/opencv` samples, `samples/dnn/face_detector/deploy.prototxt`
- `res10_300x300_ssd_iter_140000.caffemodel`
  - Source: `opencv/opencv_3rdparty`, branch `dnn_samples_face_detector_20170830`

The model is used only to locate faces and control capture quality. Final identity verification remains on the desktop server.
