"""Evaluate the same detectors and enhancement settings across WIDER FACE light subsets."""

import argparse
import csv
import hashlib
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from lighting_demo import DEFAULT_WEIGHTS, ENHANCEMENTS, Haar, YuNet


def load_annotations(archive):
    with zipfile.ZipFile(archive) as source:
        part = next(name for name in source.namelist() if name.endswith('/wider_face_val_bbx_gt.txt'))
        lines = [line.strip() for line in source.read(part).decode('utf-8-sig').splitlines() if line.strip()]
    images = {}
    index = 0
    while index < len(lines):
        image_name = lines[index]
        if not image_name.lower().endswith('.jpg'):
            raise ValueError(f'Expected an image at line {index + 1}: {image_name}')
        number = int(lines[index + 1])
        index += 2
        if number == 0 and index < len(lines) and not lines[index].lower().endswith('.jpg'):
            index += 1  # Some releases use one placeholder row after a zero count.
        entries = []
        for line in lines[index:index + number]:
            values = [int(value) for value in line.split()]
            if len(values) != 10:
                raise ValueError(f'Expected 10 face attributes: {image_name} {line}')
            if values[2] > 0 and values[3] > 0:
                entries.append({'bbox': values[:4], 'light': values[6], 'invalid': bool(values[7])})
        index += number
        if image_name in images:
            raise ValueError(f'Duplicate image: {image_name}')
        images[image_name] = entries
    return images


def choose_groups(images, count, seed):
    groups = {'normal': [], 'complex': []}
    for name, boxes in sorted(images.items()):
        flags = {box['light'] for box in boxes if not box['invalid']}
        if flags == {0}:
            groups['normal'].append(name)
        elif flags == {1}:
            groups['complex'].append(name)
    randomizer = random.Random(seed)
    eligible = {group: len(names) for group, names in groups.items()}
    sample_count = min(count, *eligible.values())
    if sample_count < 1:
        raise ValueError(f'Need both light groups: {eligible}')
    return eligible, {group: sorted(randomizer.sample(names, sample_count)) for group, names in groups.items()}


def iou(first, second):
    x, y, w, h = first
    a, b, c, d = second
    intersection = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
    union = w * h + c * d - intersection
    return intersection / union if union > 0 else 0.0


def match(detections, truth, threshold=0.5):
    valid = [entry['bbox'] for entry in truth if not entry['invalid']]
    ignored = [entry['bbox'] for entry in truth if entry['invalid']]
    matched = set()
    false_positives = 0
    for detection in detections:
        candidates = [iou(detection, box) for box in valid]
        if candidates and max(candidates) >= threshold:
            hit = int(np.argmax(candidates))
            if hit in matched:
                false_positives += 1
            else:
                matched.add(hit)
        elif not any(iou(detection, box) >= threshold for box in ignored):
            false_positives += 1
    return len(matched), false_positives, len(valid) - len(matched)


def read_image(archive, member):
    buffer = np.frombuffer(archive.read(member), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f'Invalid image: {member}')
    return image


def evaluate(args):
    labels = load_annotations(args.annotations)
    eligible, groups = choose_groups(labels, args.per_group, args.seed)
    detectors = {'YuNet': YuNet(args.weights, args.threshold), 'Haar': Haar()}
    totals = {}
    per_image = []
    with zipfile.ZipFile(args.images) as archive:
        members = {member.removeprefix('WIDER_val/images/'): member for member in archive.namelist()
                   if member.startswith('WIDER_val/images/') and member.endswith('.jpg')}
        for group, names in groups.items():
            print(f'{group}: selecting {len(names)} of {eligible[group]} images', flush=True)
            for index, name in enumerate(names, 1):
                original = read_image(archive, members[name])
                height, width = original.shape[:2]
                scale = min(1, args.max_side / max(height, width))
                image = cv2.resize(original, (max(1, round(width * scale)), max(1, round(height * scale))),
                                   interpolation=cv2.INTER_AREA) if scale < 1 else original
                adjusted = [width / image.shape[1], height / image.shape[0]] * 2
                for mode, enhance in ENHANCEMENTS.items():
                    variant = enhance(image)
                    for detector_name, detector in detectors.items():
                        detections = [[coordinate * factor for coordinate, factor in zip(found['xywh'], adjusted)]
                                      for found in detector.detect(variant)]
                        tp, fp, fn = match(detections, labels[name])
                        totals.setdefault((group, detector_name, mode), Counter()).update(tp=tp, fp=fp, fn=fn)
                        per_image.append({'group': group, 'image': name, 'detector': detector_name,
                                          'enhancement': mode, 'tp': tp, 'fp': fp, 'fn': fn})
                if index % 25 == 0 or index == len(names):
                    print(f'{group}: {index}/{len(names)}', flush=True)
    rows = []
    for (group, detector, mode), counts in totals.items():
        tp, fp, fn = counts['tp'], counts['fp'], counts['fn']
        rows.append({'group': group, 'detector': detector, 'enhancement': mode, 'images': len(groups[group]),
                     'tp': tp, 'fp': fp, 'fn': fn,
                     'precision': tp / (tp + fp) if tp + fp else None,
                     'recall': tp / (tp + fn)})
    return labels, eligible, groups, rows, per_image


def write_rows(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    sha256 = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha256.update(block)
    return sha256.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--per-group', type=int, default=120)
    parser.add_argument('--seed', type=int, default=20261204)
    parser.add_argument('--threshold', type=float, default=0.7)
    parser.add_argument('--max-side', type=int, default=960)
    args = parser.parse_args()
    if args.per_group < 1 or args.max_side < 32 or not 0 < args.threshold <= 1:
        parser.error('Invalid sample size, inference size, or score threshold')
    if args.out.exists():
        parser.error('Choose an unused output folder to preserve existing results')
    cv2.setNumThreads(2)
    labels, eligible, groups, rows, per_image = evaluate(args)
    args.out.mkdir(parents=True)
    data = {'source': 'https://shuoyang1213.me/WIDERFACE/', 'split': 'official validation',
            'data_sha256': {path.name: digest(path) for path in (args.images, args.annotations, args.weights)},
            'analysis_groups': 'All valid faces normal (0) or all valid faces exaggerated illumination (1). Mixed images excluded.',
            'annotation_image_count': len(labels), 'eligible_counts': eligible, 'selected_images': groups,
            'opencv': cv2.__version__, 'seed': args.seed, 'iou_threshold': 0.5,
            'max_input_side': args.max_side, 'yunet_score_threshold': args.threshold,
            'haar_min_neighbors': 5, 'rows': rows}
    (args.out / 'evaluation.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    write_rows(args.out / 'metrics.csv', rows)
    write_rows(args.out / 'per_image.csv', per_image)
    for row in rows:
        print(row)


if __name__ == '__main__':
    main()
