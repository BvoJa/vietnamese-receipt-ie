"""Paddle document orientation/detection + the unmodified official VieSVTR ONNX wrapper."""

import importlib.metadata
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .ocr import PaddleOCREngine
from .preprocessing import PREPROCESS_VERSION

MODEL_ID = "ngocthua830/viesvtr"
MODEL_REVISION = "61bcfb92a1010a01b8d7ed59961419667abe655f"
DETECTOR_SETTINGS = {
    "limit_side_len": 64,
    "limit_type": "min",
    "thresh": 0.3,
    "box_thresh": 0.6,
    "unclip_ratio": 1.5,
}
BENCHMARK_INTEGRITY = {
    "recognizer_pretrained_on_mcocr": True,
    "recognizer_revision": MODEL_REVISION,
    "downstream_split_disjoint": True,
    "recognizer_pretraining_overlap_with_our_test": "possible; upstream image manifest unavailable",
    "clean_end_to_end_benchmark": False,
    "license": "CC-BY-NC-4.0; code and weights non-commercial",
    "source": "https://huggingface.co/ngocthua830/viesvtr",
}


def recognizer_for(device):
    import onnxruntime as ort

    from ._vendor.viesvtr.infer import from_pretrained

    if device.startswith("gpu:"):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("Install onnxruntime-gpu 1.20.2 in the isolated Paddle environment")
        providers = [("CUDAExecutionProvider", {"device_id": int(device.split(":")[1])})]
    else:
        providers = ["CPUExecutionProvider"]
    recognizer = from_pretrained(MODEL_ID, revision=MODEL_REVISION, providers=providers)
    expected = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
    if recognizer.sess.get_providers()[0] != expected:
        raise RuntimeError("ONNX Runtime fell back from the requested execution provider")
    return recognizer


class DetectionRecognitionWorker:
    def __init__(self, device):
        from paddleocr import DocPreprocessor, TextDetection, TextLineOrientationClassification
        from paddlex.inference.pipelines.components.common.crop_image_regions import CropByPolys

        self.device = device
        self.orientation = DocPreprocessor(
            device=device, use_doc_orientation_classify=True, use_doc_unwarping=False
        )
        self.detector = TextDetection(
            model_name="PP-OCRv5_server_det", device=device, **DETECTOR_SETTINGS
        )
        self.line_orientation = TextLineOrientationClassification(
            model_name="PP-LCNet_x1_0_textline_ori", device=device
        )
        self.cropper = CropByPolys(det_box_type="quad")
        self.recognizer = recognizer_for(device)

    def run(self, images):
        if self.device.startswith("gpu:"):
            import paddle

            paddle.device.set_device(self.device)
        results = []
        for image in images:
            start = time.perf_counter()
            oriented = self.orientation.predict(image)[0]
            page = np.asarray(oriented["output_img"])
            after_orientation = time.perf_counter()
            detection = self.detector.predict(page)[0]
            polygons = np.asarray(detection["dt_polys"])
            if len(polygons) and (
                polygons.ndim != 3
                or polygons.shape[1:] != (4, 2)
                or not np.isfinite(polygons).all()
            ):
                raise ValueError("Detector must return finite quadrilateral text-line polygons")
            after_detection = time.perf_counter()
            crops = self.cropper(page, polygons)
            if len(crops) != len(polygons):
                raise RuntimeError("Rectification lost detected lines")
            after_rectify = time.perf_counter()
            orientations = self.line_orientation.predict(crops, batch_size=32) if crops else []
            if len(orientations) != len(crops):
                raise RuntimeError("Line orientation lost crops")
            angles = [int(item["class_ids"][0]) for item in orientations]
            crops = [
                np.rot90(crop, 2).copy() if angle == 1 else crop
                for crop, angle in zip(crops, angles, strict=True)
            ]
            after_crop = time.perf_counter()
            recognized = [self.recognizer(crop[:, :, ::-1].copy()) for crop in crops]
            elapsed = time.perf_counter()
            texts, scores = zip(*recognized, strict=True) if recognized else ([], [])
            results.append(
                {
                    "rec_texts": list(texts),
                    "rec_scores": list(scores),
                    "rec_polys": polygons,
                    "doc_preprocessor_res": {"angle": oriented["angle"], "output_img": page},
                    "hybrid_metadata": {
                        "detected_lines": len(polygons),
                        "line_orientation_classes": angles,
                        "blank_recognitions": sum(not text.strip() for text in texts),
                        "detection_scores": np.asarray(detection.get("dt_scores", [])).tolist(),
                        "recognition_providers": self.recognizer.sess.get_providers(),
                        "timing_ms": {
                            "orientation": (after_orientation - start) * 1000,
                            "detection": (after_detection - after_orientation) * 1000,
                            "rectification": (after_rectify - after_detection) * 1000,
                            "line_orientation": (after_crop - after_rectify) * 1000,
                            "recognition": (elapsed - after_crop) * 1000,
                            "total": (elapsed - start) * 1000,
                        },
                    },
                }
            )
        return results


class PaddleVieSVTREngine(PaddleOCREngine):
    def __init__(self, cache_dir, device="cpu"):
        super().__init__(cache_dir, device=device)
        self.workers = None
        self.executors = None

    def signature(self):
        try:
            runtime_version = importlib.metadata.version("onnxruntime-gpu")
        except importlib.metadata.PackageNotFoundError:
            runtime_version = importlib.metadata.version("onnxruntime")
        return {
            "backend": "paddle-detection-viesvtr-v7",
            "paddleocr": importlib.metadata.version("paddleocr"),
            "paddlepaddle": importlib.metadata.version(
                "paddlepaddle-gpu" if self.device.startswith("gpu:") else "paddlepaddle"
            ),
            "onnxruntime": runtime_version,
            "device": self.device,
            "detector": "PP-OCRv5_server_det",
            "detector_settings": DETECTOR_SETTINGS,
            "textline_orientation": "PP-LCNet_x1_0_textline_ori",
            "recognizer": MODEL_ID,
            "recognizer_revision": MODEL_REVISION,
            "wrapper": "official-unmodified",
            "orientation": True,
            "unwarping": False,
            "crop": "paddlex-CropByPolys-quad",
            "preprocessing": PREPROCESS_VERSION,
            "benchmark_integrity": BENCHMARK_INTEGRITY,
        }

    def _predict(self, images):
        root = logging.getLogger()
        previous = root.level
        try:
            if self.workers is None:
                devices = (
                    [f"gpu:{i}" for i in self.device[4:].split(",")]
                    if self.device.startswith("gpu:")
                    else ["cpu"]
                )
                self.workers = [None] * len(devices)
                self.executors = [ThreadPoolExecutor(max_workers=1) for _ in devices]
                # Construct and reuse native predictors on their owning persistent thread.
                for index, device in enumerate(devices):
                    self.executors[index].submit(self._initialize, index, device).result()
            futures = [
                executor.submit(self.workers[i].run, images[i :: len(self.workers)])
                for i, executor in enumerate(self.executors)
            ]
            parts = [future.result() for future in futures]
            return [parts[i % len(parts)][i // len(parts)] for i in range(len(images))]
        finally:
            root.setLevel(previous)

    def _initialize(self, index, device):
        self.workers[index] = DetectionRecognitionWorker(device)

    def close(self):
        for executor in self.executors or []:
            executor.shutdown(wait=True)

    def _save(self, item, result):
        item[1]["ocr_stage"] = result["hybrid_metadata"]
        return super()._save(item, result)
