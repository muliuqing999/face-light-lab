from pathlib import Path
import json
import tempfile

import cv2
import streamlit as st

from media_pipeline import decode_image, make_detector, png_bytes, process_image, process_video


ROOT = Path(__file__).resolve().parent
MODES = {'不增强': 'None', 'Gamma': 'Gamma', 'CLAHE': 'CLAHE', '单尺度 Retinex': 'Retinex'}
st.set_page_config(page_title='复杂光照条件下的人脸检测', page_icon='◩', layout='wide')
cv2.setNumThreads(2)
st.markdown('''<style>
    .stApp { background: #edf2f4; color: #152e3e; }
    [data-testid="stHeader"] { background: #edf2f4; }
    .stMainBlockContainer, .block-container { max-width: 1160px; padding-top: 3rem; }
    h1, h2, h3 { font-family: "Microsoft YaHei UI", "Noto Sans CJK SC", sans-serif; letter-spacing: -.035em; }
    [data-testid="stFileUploaderDropzone"] { background: #fff; border: 1px dashed #6890a3; }
    [data-testid="stImage"] img { border-radius: 2px; border: 1px solid #b7c8d0; }
    .stDownloadButton button { border-color: #6890a3; }
</style>''', unsafe_allow_html=True)

st.title('复杂光照条件下的人脸检测')
st.caption('同一输入，比较增强前后的检测框。')
main, options = st.columns([7, 3], gap='large')
with options:
    st.subheader('检测设置')
    detector_name = st.selectbox('检测器', ('YuNet', 'Haar'))
    enhancement = st.selectbox('增强方法', tuple(MODES), index=1)
    if detector_name == 'YuNet':
        threshold = st.slider('检测分数阈值', .05, .95, .70, .05)
    else:
        threshold = st.slider('候选框最少邻居数', 1, 12, 5)
with main:
    st.subheader('输入素材')
    input_type = st.radio('输入类型', ['图片', '视频'], horizontal=True)
    suffixes = ['jpg', 'jpeg', 'png', 'webp'] if input_type == '图片' else ['mp4', 'avi', 'mov', 'mkv']
    uploaded = st.file_uploader('选择素材', type=suffixes)
    use_demo = st.checkbox('使用内置样例', value=True)
    samples = {'低照度（原实验）':'astronaut_dark.png','正常光照':'astronaut.png','逆光':'backlight.png','低照度':'low.png','局部强光':'glare.png','光照不均':'uneven.png'}
    if use_demo and input_type == '图片':
        sample = st.selectbox('样例光照条件', tuple(samples))
        st.caption('除正常光照外均为同一公开样图的模拟结果。')
    start = st.button('开始检测', type='primary')

if start:
    st.session_state.pop('detection_result', None)
    try:
        if uploaded and uploaded.size > 60 * 1024 * 1024:
            raise ValueError('文件超过 60 MB，请先缩短或压缩素材。')
        if not use_demo and uploaded is None:
            raise ValueError('请上传文件，或勾选使用内置样例。')
        detector = make_detector(detector_name, threshold)
        mode = MODES[enhancement]
        metadata = {'detector': detector_name, 'enhancement': mode, 'threshold': threshold}
        if input_type == '图片':
            contents = uploaded.getvalue() if uploaded else (ROOT / 'data' / samples[sample]).read_bytes()
            before, after, boxes_before, boxes_after = process_image(decode_image(contents), detector, mode)
            metadata.update({'before': boxes_before, 'after': boxes_after, 'coordinate_format': 'xywh on output image'})
            st.session_state.detection_result = {'kind': 'image', 'before': png_bytes(before),
                                                  'after': png_bytes(after), 'metadata': metadata}
        else:
            bar = st.progress(0.0, text='正在处理视频')
            with tempfile.TemporaryDirectory(prefix='face_light_') as work:
                work = Path(work)
                if uploaded:
                    source = work / f"input{Path(uploaded.name).suffix.lower()}"
                    source.write_bytes(uploaded.getvalue())
                else:
                    source = ROOT / 'data' / 'astronaut_exposure.mp4'
                destination = work / 'comparison.mp4'
                advance = lambda count, total: bar.progress(min(.98, count / total) if total else 0.0,
                                                             text=f'已处理 {count} 帧')
                _, video_stats = process_video(source, destination, detector, mode, advance)
                metadata.update(video_stats)
                st.session_state.detection_result = {'kind': 'video', 'after': destination.read_bytes(),
                                                      'metadata': metadata}
            bar.empty()
    except (ValueError, RuntimeError, OSError, cv2.error) as error:
        st.error(str(error))

result = st.session_state.get('detection_result')
if result:
    metadata = result['metadata']
    st.divider()
    st.subheader('检测结果')
    st.caption(f"{metadata['detector']} / {metadata['enhancement']} / 阈值 {metadata['threshold']}")
    if result['kind'] == 'image':
        before, after = st.columns(2)
        before.image(result['before'], caption=f"增强前 · {len(metadata['before'])} 个框", use_column_width=True)
        after.image(result['after'], caption=f"增强后 · {len(metadata['after'])} 个框", use_column_width=True)
        st.download_button('保存增强后的检测图', result['after'], 'face_detection.png', 'image/png')
    else:
        st.caption(f"左侧增强前，右侧增强后。共 {metadata['frames']} 帧，导出视频仅含画面。")
        st.video(result['after'], format='video/mp4')
        st.download_button('保存对比视频', result['after'], 'face_detection.mp4', 'video/mp4')
    st.download_button('保存检测记录', json.dumps(metadata, indent=2), 'face_detection.json', 'application/json')
