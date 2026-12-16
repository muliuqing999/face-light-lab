# 复杂光照条件下的人脸检测

[**打开在线实验**](https://muliuqing999.github.io/face-light-lab/) · [下载项目 ZIP](https://github.com/muliuqing999/face-light-lab/archive/refs/heads/main.zip) · [查看完整指标](runs/02_wider/metrics.csv)

逆光、低照度、局部强光和光照不均如何影响人脸检测？这个项目用 YuNet 和 Haar 对比 Gamma、CLAHE 与单尺度 Retinex，在 WIDER FACE 验证集中检验增强对漏检和误检的影响。

![YuNet 在阈值 0.90 下对原图、人工暗图、Gamma、CLAHE、Retinex 的检测结果](runs/my_first_yunet90/comparison.png)

## 用手机做一次对照

<img src="demo-qr.png" width="162" alt="扫码打开人脸检测实验">

1. 点击光照样例即可自动检测。左图为输入，右图为增强结果。默认逆光样例用 Haar 和 CLAHE，最少邻居数为 5。注意右图脸上的黄色框。
2. 点“局部强光”，网页会切换到 YuNet、单尺度 Retinex 和分数阈值 0.70。观察原本有框的脸在增强后是否漏检。还可试“低照度”和“光照不均”。四种输入均来自同一张公开航天员照片的模拟处理，不计入验证集指标。
3. 若想保持设置不变，请取消勾选“切换样例时使用推荐参数”。手动修改设置后点“开始检测”。单独点击“暗光阈值实验”可回到旧版暗图，比较 YuNet 在 0.90 与 0.70 下的结果。
4. 点击“选择照片”，使用本人或获授权的图片。可保存左右对比图和 JSON 坐标记录。网页使用 OpenCV.js 在浏览器内计算，所选照片不会发送到服务器。首次加载需下载约 11 MB 检测组件。

网页的“视频演示”可播放、下载一段 48 帧的曝光变化样例。要对自己的视频逐帧检测和导出 MP4，请使用下方 Python 程序。项目仅定位人脸，不识别身份。

## 运行本地程序

建议使用 Python 3.10–3.12 和独立虚拟环境。下载 ZIP 并解压后，在包含 app.py 的目录执行以下命令。

~~~sh
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
~~~

在浏览器中选择图片或视频，可直接使用内置样例。上传自己的视频时建议先用短片测试。程序输出带框 MP4，不保留音频。权重和测试素材已随仓库提供，CPU 即可运行。

### 单图实验

~~~sh
python lighting_demo.py --threshold 0.90 --out outputs/yunet90
python lighting_demo.py --detector haar --out outputs/haar
~~~

每次运行请使用新的输出目录。查看 comparison.png 和 detections.json。基准样例先把像素乘以 0.06，再分别进行三种增强。Gamma 指数为 0.45，CLAHE 使用 Lab 的 L 通道、8×8 网格和 2.0 的裁剪限制，Retinex 使用标准差为 24 的高斯核。

## 实验结果

WIDER FACE 官方验证集含 3,226 张标注图。仅按有效框分组，照明标签全为 0 的图片进入正常候选集，全为 1 的图片进入复杂候选集。排除混合标签及无有效框的图片。复杂组 107 张全部使用，正常组从 2,775 张候选里以种子 20261204 抽取 107 张。

| 光照组 | YuNet 输入 | 正确框 | 误检 | 漏检 | 精确率 | 召回率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 复杂 | 原图 | 213 | 7 | 60 | 96.82% | 78.02% |
| 复杂 | CLAHE | 218 | 10 | 55 | 95.61% | 79.85% |
| 正常 | 原图 | 825 | 85 | 565 | 90.66% | 59.35% |
| 正常 | CLAHE | 824 | 89 | 566 | 90.25% | 59.28% |

复杂组应用 CLAHE 后，YuNet 的正确框净增 5 个，误检增加 3 个。正常组正确框少了 1 个。两组的人脸尺寸和密度不同，应优先比较同组中增强前后的变化。单图的候选框分数与数据集精确率是不同的量。

评测使用 OpenCV 4.10.0，图像长边上限 960 像素，预测框映射回原图。YuNet 分数阈值 0.70、NMS 阈值 0.30，Haar 最少邻居数 5、尺度倍率 1.10、最小窗 24×24。IoU 至少为 0.50 的一对一匹配计为正确框。统计全组后计算精确率和召回率。该子集评测不等同于 WIDER FACE 官方 AP 排行。

### 复现带标注的评测

遵守 [WIDER FACE 使用条款](https://shuoyang1213.me/WIDERFACE/)，从香港中文大学发布的 [验证集](https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/833d07e7bf3860f294242312fe95eed0561eeb17/data/WIDER_val.zip) 和 [标注](https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/833d07e7bf3860f294242312fe95eed0561eeb17/data/wider_face_split.zip) 获取两个 ZIP，放在 data 目录中，无需解压。仓库未分发原始数据集。

~~~sh
python evaluate_wider.py --images data/WIDER_val.zip --annotations data/wider_face_split.zip --out outputs/wider --per-group 107 --seed 20261204
~~~

[样本清单、参数与校验值](runs/02_wider/evaluation.json) · [16 组汇总](runs/02_wider/metrics.csv) · [1,712 条逐图记录](runs/02_wider/per_image.csv)

## 代码与来源

| 文件 | 用途 |
| --- | --- |
| app.py、media_pipeline.py | Streamlit 操作界面、图片和视频处理 |
| lighting_demo.py | 两种检测器、三种增强与单图实验 |
| evaluate_wider.py | 子集划分、交并比匹配及评测 |
| build_demo_media.py | 从公开照片生成暗图和曝光视频 |
| docs/ | 独立的 GitHub Pages 网页，包含 OpenCV.js 与推理所需文件 |

- [YuNet 论文](https://doi.org/10.1007/s11633-023-1423-y) 和 [OpenCV Zoo 预训练模型](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)，保留 [MIT 许可](weights/YuNet-LICENSE.txt)。
- [Haar 级联](https://doi.org/10.1109/CVPR.2001.990517)，[OpenCV 正脸级联及原许可](docs/haarcascade_frontalface_default.xml)。
- [OpenCV.js 4.10.0](https://www.npmjs.com/package/@techstark/opencv-js/v/4.10.0-release.1) 与 [Apache 2.0 许可](docs/opencv-license.txt)。
- [NASA 公有领域照片](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)，由 scikit-image 分发。演示视频由这张静态照片生成，仅用于功能测试。
- [CLAHE](https://doi.org/10.1016/B978-0-12-336156-1.50061-6) 和 [单尺度 Retinex](https://doi.org/10.1109/83.557356)。
