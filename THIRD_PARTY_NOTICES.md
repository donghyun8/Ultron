# Third-party components

- MiniFASNet ONNX assets derive from Minivision's Silent-Face-Anti-Spoofing model. Preserve the [original notice](edge/models/MINIFASNET_NOTICE.md) and [Apache 2.0 license](edge/models/MINIFASNET_LICENSE.txt). Both fixed and dynamic batch exports retain that attribution.
- The face detector architecture is from OpenCV's `samples/dnn/face_detector/deploy.prototxt`. Its Caffe weights are obtained from the official `opencv/opencv_3rdparty` repository using [the download helper](tools/fetch_face_detector.py).
- InsightFace, faster-whisper, Qwen and other runtime components are installed or downloaded separately. Their upstream software and model terms continue to apply.

This file records component provenance; it does not assign a new license to the project as a whole.
