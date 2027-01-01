# Pretrained model notices

The application uses the following pretrained ONNX models from OpenCV Zoo. The downloader validates each downloaded model against its expected SHA-256 digest.

| Model | Upstream project | License noted by downloader | SHA-256 |
|---|---|---|---|
| YuNet face detector (`face_detection_yunet_2023mar.onnx`) | [OpenCV Zoo – face_detection_yunet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| SFace face recogniser (`face_recognition_sface_2021dec.onnx`) | [OpenCV Zoo – face_recognition_sface](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache-2.0 | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |

The downloader’s source comments are not a substitute for reviewing current upstream model cards, licences, and any training-data terms. Verify those terms before deployment or redistribution.
