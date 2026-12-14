"""Compare face detection on one image before and after synthetic darkening."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / 'weights' / 'face_detection_yunet_2023mar.onnx'


def load_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot decode image: {path}')
    return image


def save_png(path, image):
    ok, buffer = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError(f'Cannot encode image: {path}')
    buffer.tofile(path)


def gamma_correct(image, exponent=0.45):
    lut = np.rint(255 * (np.arange(256) / 255) ** exponent).astype(np.uint8)
    return cv2.LUT(image, lut)


def clahe_luminance(image, clip_limit=2.0, tile_size=8):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def single_scale_retinex(image, sigma=24):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light = lab[:, :, 0].astype(np.float32)
    estimated_illumination = cv2.GaussianBlur(light, (0, 0), sigma)
    reflectance = np.log1p(light) - np.log1p(estimated_illumination)
    low, high = np.percentile(reflectance, [1, 99])
    if high - low < 1e-6:
        return image.copy()
    lab[:, :, 0] = np.rint(255 * np.clip((reflectance - low) / (high - low), 0, 1)).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


ENHANCEMENTS = {'None': lambda image: image, 'Gamma': gamma_correct,
                'CLAHE': clahe_luminance, 'Retinex': single_scale_retinex}


class YuNet:
    def __init__(self, model_path, score_threshold):
        if not model_path.is_file():
            raise FileNotFoundError(f'YuNet weights not found: {model_path}')
        # Read via an ordinary file handle so Windows Unicode workspace paths work.
        model = np.frombuffer(model_path.read_bytes(), dtype=np.uint8)
        self.detector = cv2.FaceDetectorYN.create('onnx', model, np.empty(0, np.uint8),
                                                 (320, 320), score_threshold, 0.3, 5000)

    def detect(self, image):
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        return [] if faces is None else [
            {'xywh': [float(value) for value in face[:4]], 'score': float(face[-1])}
            for face in sorted(faces, key=lambda candidate: float(candidate[-1]), reverse=True)
        ]


class Haar:
    def __init__(self, min_neighbors=5):
        model_path = Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'
        self.detector = cv2.CascadeClassifier(str(model_path))
        if self.detector.empty():
            raise FileNotFoundError(f'OpenCV Haar model not found: {model_path}')
        self.min_neighbors = min_neighbors

    def detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=self.min_neighbors,
                                              minSize=(24, 24))
        return [{'xywh': [int(value) for value in box], 'score': None} for box in faces]


def display_tile(image, label, detections):
    annotated = image.copy()
    for face in detections:
        x, y, width, height = np.rint(face['xywh']).astype(int)
        cv2.rectangle(annotated, (x, y), (x + width, y + height), (0, 224, 255), 2)
        if face['score'] is not None:
            cv2.putText(annotated, f"{face['score']:.3f}", (max(0, x), max(15, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 224, 255), 1, cv2.LINE_AA)
    preview = cv2.resize(annotated, (288, 288), interpolation=cv2.INTER_AREA)
    tile = np.full((342, 300, 3), 246, dtype=np.uint8)
    tile[43:331, 6:294] = preview
    cv2.putText(tile, f'{label} | {len(detections)} face(s)', (8, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (24, 35, 39), 1, cv2.LINE_AA)
    return tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=ROOT / 'data' / 'astronaut.png')
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--detector', choices=('yunet', 'haar'), default='yunet')
    parser.add_argument('--threshold', type=float, default=0.7)
    parser.add_argument('--dark-factor', type=float, default=0.06)
    args = parser.parse_args()
    if not (0 < args.dark_factor <= 1 and 0 < args.threshold <= 1):
        parser.error('Exposure factor and threshold must be in (0, 1]')
    if args.out.exists():
        parser.error('Choose an unused output folder to preserve existing results')

    image = load_image(args.image)
    dark = np.rint(image.astype(np.float32) * args.dark_factor).astype(np.uint8)
    variants = {'Original': image, 'Darkened': dark, 'Gamma': gamma_correct(dark),
                'CLAHE': clahe_luminance(dark), 'SSR': single_scale_retinex(dark)}
    detector = YuNet(args.weights, args.threshold) if args.detector == 'yunet' else Haar()
    results = []
    tiles = []
    for label, variant in variants.items():
        detected = detector.detect(variant)
        results.append({'condition': label, 'detections': detected})
        tiles.append(display_tile(variant, label, detected))
        print(label, detected)

    args.out.mkdir(parents=True)
    description = {
        'opencv': cv2.__version__, 'image': args.image.name,
        'image_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
        'detector': args.detector,
        'settings': ({'score_threshold': args.threshold, 'nms_threshold': 0.3,
                      'weights_sha256': hashlib.sha256(args.weights.read_bytes()).hexdigest()}
                     if args.detector == 'yunet' else {'min_neighbors': 5, 'scale_factor': 1.1, 'min_size': [24, 24]}),
        'dark_factor': args.dark_factor, 'gamma_exponent': 0.45,
        'clahe_clip_limit': 2.0, 'clahe_tile_size': [8, 8],
        'retinex_sigma': 24, 'retinex_percentiles': [1, 99], 'results': results,
    }
    (args.out / 'detections.json').write_text(json.dumps(description, indent=2), encoding='utf-8')
    save_png(args.out / 'comparison.png', np.concatenate(tiles, axis=1))


if __name__ == '__main__':
    main()
