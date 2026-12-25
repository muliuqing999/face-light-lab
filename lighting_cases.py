"""Generate four controlled illumination inputs from the public astronaut sample."""
from pathlib import Path
import json
import cv2
import numpy as np
from lighting_demo import ROOT, DEFAULT_WEIGHTS, load_image, save_png, ENHANCEMENTS, YuNet, Haar

def variants(a):
    y,x=np.indices(a.shape[:2])
    def light(k):
        return np.clip(a.astype(float)*np.asarray(k)[...,None],0,255).astype('uint8')
    return {
        'backlight':light(0.14+1.38/(1+np.exp(-(abs(x-222)-119)/20))/(1+np.exp((y-212)/25))),
        'low':light(.13),
        'glare':light(1+2.8*np.exp(-((x-240)**2+(y-115)**2)/2800)),
        'uneven':light(.13+.92/(1+np.exp((225-x)/10)))
    }

def main():
    out=ROOT/'runs'/'05_lighting'
    out.mkdir(parents=True,exist_ok=True)
    base=load_image(ROOT/'data'/'astronaut.png')
    detectors={'YuNet':YuNet(DEFAULT_WEIGHTS,.70),'Haar':Haar(5)}
    log=[]
    for scene,frame in variants(base).items():
        save_png(ROOT/'data'/f'{scene}.png',frame)
        for mode,enhance in ENHANCEMENTS.items():
            processed=enhance(frame)
            if mode!='None':
                save_png(out/f'{scene}_{mode}.png',processed)
            for name,model in detectors.items():
                log.append(dict(scene=scene,enhancement=mode,detector=name,boxes=model.detect(processed)))
    (out/'results.json').write_text(json.dumps(log,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
