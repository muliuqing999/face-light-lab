"""Image and video processing shared by the local demonstration app."""

import math
import shutil
import subprocess

import cv2
import numpy as np

from lighting_demo import ENHANCEMENTS, Haar, YuNet, DEFAULT_WEIGHTS


def make_detector(name, threshold):
    return YuNet(DEFAULT_WEIGHTS, float(threshold)) if name == 'YuNet' else Haar(int(threshold))


def decode_image(contents):
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('图片无法读取。请选有效的 JPG、PNG 或 WebP 文件。')
    return image


def overlay(image, faces):
    output = image.copy()
    for face in faces:
        x, y, w, h = [round(coordinate) for coordinate in face['xywh']]
        cv2.rectangle(output, (x, y), (x + w, y + h), (36, 204, 255), 2)
        if face['score'] is not None:
            cv2.putText(output, f"{face['score']:.2f}", (max(0, x), max(17, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (36, 204, 255), 2, cv2.LINE_AA)
    return output


def process_image(image, detector, mode):
    height, width = image.shape[:2]
    scale = min(1, 960 / max(height, width))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    enhanced = ENHANCEMENTS[mode](image)
    before = detector.detect(image)
    after = detector.detect(enhanced) if mode != 'None' else before
    return overlay(image, before), overlay(enhanced, after), before, after


def png_bytes(image):
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('无法编码检测结果。')
    return data.tobytes()


def ffmpeg_path():
    path = shutil.which('ffmpeg')
    if path:
        return path
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise RuntimeError('缺少视频编码器。请先安装 requirements.txt 中的依赖。') from error
    return imageio_ffmpeg.get_ffmpeg_exe()


def process_video(source, destination, detector, mode, progress=None):
    capture = cv2.VideoCapture(str(source))
    writer = None
    first_comparison = None
    frame_count = before_sum = after_sum = 0
    intermediate = destination.with_suffix('.avi')
    try:
        if not capture.isOpened():
            raise ValueError('视频无法打开。请尝试常见编码的 MP4 或 AVI。')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        total = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            before_image, after_image, before, after = process_image(frame, detector, mode)
            comparison = np.hstack((before_image, after_image))
            if writer is None:
                if comparison.shape[0] % 2:
                    comparison = cv2.copyMakeBorder(comparison, 0, 1, 0, 0, cv2.BORDER_REPLICATE)
                first_comparison = comparison
                height, width = comparison.shape[:2]
                writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*'MJPG'), fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError('无法创建视频结果文件。')
            elif comparison.shape[0] % 2:
                comparison = cv2.copyMakeBorder(comparison, 0, 1, 0, 0, cv2.BORDER_REPLICATE)
            writer.write(comparison)
            frame_count += 1
            before_sum += len(before)
            after_sum += len(after)
            if progress and frame_count % 5 == 0:
                progress(frame_count, total)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if not frame_count:
        raise ValueError('视频没有可解码的画面。')
    try:
        subprocess.run([ffmpeg_path(), '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
                        '-i', str(intermediate), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-threads', '2', '-movflags', '+faststart', str(destination)], check=True,
                       capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except subprocess.CalledProcessError as error:
        raise RuntimeError('结果视频编码失败。请尝试较短的视频。') from error
    return first_comparison, {'frames': frame_count, 'fps': fps, 'before_faces_across_frames': before_sum,
                              'after_faces_across_frames': after_sum}
