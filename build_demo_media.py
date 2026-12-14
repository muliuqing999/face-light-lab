"""Create the public-domain demo inputs from the bundled NASA photograph."""

import cv2
import numpy as np

from lighting_demo import ROOT, load_image, save_png


def main():
    folder = ROOT / 'data'
    image = load_image(folder / 'astronaut.png')
    intensity = lambda factor: np.rint(image.astype(np.float32) * factor).astype(np.uint8)
    save_png(folder / 'astronaut_dark.png', intensity(.06))
    height, width = image.shape[:2]
    video = cv2.VideoWriter(str(folder / 'astronaut_exposure.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                            12.0, (width, height))
    if not video.isOpened():
        raise RuntimeError('Cannot create demo video')
    try:
        for factor in np.r_[np.geomspace(1, .04, 18), np.full(12, .04), np.geomspace(.04, 1, 18)]:
            video.write(intensity(factor))
    finally:
        video.release()


if __name__ == '__main__':
    main()
