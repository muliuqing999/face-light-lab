# 复杂光照条件下的人脸检测

[**打开在线实验**](https://muliuqing999.github.io/face-light-lab/) · [下载离线演示](https://github.com/muliuqing999/face-light-lab/raw/refs/heads/main/offline.html) · [下载项目 ZIP](https://github.com/muliuqing999/face-light-lab/archive/refs/heads/main.zip) · [查看完整指标](runs/02_wider/metrics.csv)

逆光、低照度、局部强光和光照不均如何影响人脸检测？这个项目用 YuNet 和 Haar 对比 Gamma、CLAHE 与单尺度 Retinex，在 WIDER FACE 验证集中检验增强对漏检和误检的影响。

| [逆光](https://muliuqing999.github.io/face-light-lab/?scene=backlight) | [低照度](https://muliuqing999.github.io/face-light-lab/?scene=low) | [局部强光](https://muliuqing999.github.io/face-light-lab/?scene=glare) | [光照不均](https://muliuqing999.github.io/face-light-lab/?scene=uneven) |
| :---: | :---: | :---: | :---: |
| ![逆光输入](data/backlight.png) | ![低照度输入](data/low.png) | ![强光输入](data/glare.png) | ![不均匀照明输入](data/uneven.png) |
| ![逆光局部均衡化](runs/05_lighting/backlight_CLAHE.png) | ![低照度伽马校正](runs/05_lighting/low_Gamma.png) | ![强光下的 Retinex](runs/05_lighting/glare_Retinex.png) | ![不均匀光照下的 Retinex](runs/05_lighting/uneven_Retinex.png) |
| Haar + CLAHE | Haar + Gamma | YuNet + Retinex | YuNet + Retinex |

上排是模拟输入，下排是增强图。点击场景名可查看实际检测框。**逆光样例增强后找到了原来漏掉的脸，局部强光样例增强后却丢失了原有的人脸框。** 不同列的推荐参数不同，请在同一列内对照。

## 用手机做一次对照

<img src="demo-qr.png" width="162" alt="扫码打开人脸检测实验">

1. 点击光照样例即可自动检测。左图为输入，右图为增强结果。默认逆光样例用 Haar 和 CLAHE，最少邻居数为 5。注意右图脸上的黄色框。
2. 点“局部强光”，网页会切换到 YuNet、单尺度 Retinex 和分数阈值 0.70。观察原本有框的脸在增强后是否漏检。还可试“低照度”和“光照不均”。四种输入均来自同一张公开航天员照片的模拟处理，不计入验证集指标。
3. 若想保持设置不变，请取消勾选“切换样例时使用推荐参数”。手动修改设置后点“开始检测”。单独点击“暗光阈值实验”可回到旧版暗图，比较 YuNet 在 0.90 与 0.70 下的结果。
4. 点击“选择照片”，使用本人或获授权的图片。可保存左右对比图和 JSON 坐标记录。网页使用 OpenCV.js 在浏览器内计算，所选照片不会发送到服务器。首次加载需下载约 11 MB 检测组件。

网页的“视频演示”可播放、下载一段 48 帧的曝光变化样例。要对自己的视频逐帧检测和导出 MP4，请使用下方 Python 程序。项目仅定位人脸，不识别身份。

**离线演示**　下载约 20 MB 的 `offline.html`，或解压项目 ZIP 后直接双击根目录中的同名文件。使用 Edge 或 Chrome 即可运行内置样例和图片检测，无需安装 Python。离线网页内含检测模型和[预录对比视频](docs/video_export.mp4)。

## 运行本地程序

建议使用 Python 3.10–3.12 和独立虚拟环境。下载 ZIP 并解压后，在包含 app.py 的目录执行以下命令。

~~~sh
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
~~~

选择“图片”，勾选“使用内置样例”，在“样例光照条件”中选择场景。**本地版需手动设置检测器和参数**，点“开始检测”后查看左右两图。下表给出了复现网页推荐效果的设置。

| 场景 | 检测器 | 增强方法 | 参数 | 增强前后观察 |
| --- | --- | --- | --- | --- |
| 逆光 | Haar | CLAHE 局部均衡化 | 最少邻居数 5 | 从无框到检出人脸 |
| 低照度 | Haar | Gamma 伽马校正 | 最少邻居数 5 | 从无框到检出人脸 |
| 局部强光 | YuNet | 单尺度 Retinex | 分数阈值 0.70 | 增强前有框，增强后漏检 |
| 光照不均 | YuNet | 单尺度 Retinex | 分数阈值 0.70 | 两边都有框，观察阴影和分数变化 |

“正常光照”保留原始照片。四场景中的“低照度”将像素乘以 0.13，“低照度（原实验）”使用 0.06 倍亮度，供阈值实验使用。两者都只模拟亮度降低，不模拟夜间传感器噪声。

切换到“视频”可试用内置曝光视频。使用自选素材时，取消勾选“使用内置样例”并上传已获授权的文件。系统支持保存带框图片、无声对比视频和检测记录。模型和测试素材随仓库提供，CPU 即可运行。[功能复核记录](runs/03_ui/功能复核.txt)

### 复现四种光照的 32 组检测

~~~sh
python lighting_cases.py
~~~

这条命令会重新生成 `data/` 下四张模拟输入及 [12 张增强图](runs/05_lighting/)，并更新[检测框和分数记录](runs/05_lighting/results.json)。每个场景都跑两种检测器，分别用原图、Gamma、CLAHE、Retinex 作为输入，共 4 × 2 × 4 = 32 组。Haar 不提供分数，记录中的 `score` 为 `null`。

### 单图实验

~~~sh
python lighting_demo.py --threshold 0.90 --out outputs/yunet90
python lighting_demo.py --detector haar --out outputs/haar
~~~

每次运行请使用新的输出目录。查看 comparison.png 和 detections.json。基准样例先把像素乘以 0.06，再分别进行三种增强。Gamma 指数为 0.45，CLAHE 使用 Lab 的 L 通道、8×8 网格和 2.0 的裁剪限制，Retinex 使用标准差为 24 的高斯核。

## WIDER FACE 验证集结果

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

### 哪些框是误检？

下列案例记录了同一张图用 YuNet 直接检测和先做 CLAHE 的结果。可按记录中的文件名对照验证集和逐图统计。仓库只提供这些案例的检测数据，不包含对应照片。

- [雪地滑雪](runs/04_cases/雪地滑雪/04_检测明细.json)中，原来漏掉的人脸在增强后被检出，检测框与人工标注的交并比约为 0.86。
- [美式橄榄球](runs/04_cases/美式橄榄球/05_复核记录.json)中，新增的两个框和标注人脸都没有重叠，五张标注脸仍然漏检。
- [节庆场景](runs/04_cases/节庆场景/04_检测明细.json)中，正确框从 6 个增加到 8 个，仍有 11 张标注脸未检出。

## 代码与来源

| 文件 | 用途 |
| --- | --- |
| app.py、media_pipeline.py | Streamlit 操作界面、图片和视频处理 |
| lighting_demo.py | 两种检测器、三种增强与单图实验 |
| lighting_cases.py | 生成四种模拟光照并运行所有增强与检测组合 |
| evaluate_wider.py | 子集划分、交并比匹配及评测 |
| build_demo_media.py | 从公开照片生成暗图和曝光视频 |
| docs/ | 独立的 GitHub Pages 网页，包含 OpenCV.js 与推理所需文件 |

- [YuNet 论文](https://doi.org/10.1007/s11633-023-1423-y) 和 [OpenCV Zoo 预训练模型](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)，保留 [MIT 许可](weights/YuNet-LICENSE.txt)。
- [Haar 级联](https://doi.org/10.1109/CVPR.2001.990517)，[OpenCV 正脸级联及原许可](docs/haarcascade_frontalface_default.xml)。
- [OpenCV.js 4.10.0](https://www.npmjs.com/package/@techstark/opencv-js/v/4.10.0-release.1) 与 [Apache 2.0 许可](docs/opencv-license.txt)。
- [NASA 公有领域照片](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)，由 scikit-image 分发。演示视频由这张静态照片生成，仅用于功能测试。
- [CLAHE](https://doi.org/10.1016/B978-0-12-336156-1.50061-6) 和 [单尺度 Retinex](https://doi.org/10.1109/83.557356)。
