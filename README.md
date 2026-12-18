# 风格迁移：让照片向一幅画靠近

人工智能通识 · 选题研究 · 第 24 个选题「AI绘画大师」

在线页面：<https://123456789awdrgy.github.io/ai-painting/>

这个项目没有训练风格网络。它用 ImageNet 上预训练的 VGG-19 提取特征，按 Gatys、Ecker 与 Bethge (2015/2016) 的目标函数，直接对一张输出图的像素做 L-BFGS 优化：

- 内容：`relu4_2` 的特征与内容图接近；
- 风格：`relu1_1`、`relu2_1`、`relu3_1`、`relu4_1`、`relu5_1` 的 Gram 矩阵与风格图接近；
- 输出：内容损失 + β × 风格损失，β = 5×10⁵；
- 每张图 300 步，输出 480×360；网页首页的对比图是 720×540。

VGG-19 的权重始终冻结，改的只有输出图像。页面包含 4 张内容图 × 4 种风格（Candy / Mosaic / Udnie / Rain Princess）的结果、方法公式、过程帧、参数对照、应用场景、失败案例和完整代码，另有一个在浏览器内运行的 ONNX 风格迁移演示。风格参考图取自 [fast-neural-style 示例](https://github.com/pytorch/examples/tree/main/fast_neural_style/images/style-images)（pytorch/examples）；风格图的权利状况见下文「结果与边界」。

## 文件

| 文件 | 内容 |
| --- | --- |
| `index.html` | 当前线上展示页（暗色画廊版；样式与交互内联维护） |
| `demo/` | 浏览器演示：ONNX Runtime、wasm 与 4 个 int8 量化模型 |
| `style_transfer.py` | 风格迁移的核心实现与命令行入口 |
| `experiments.py` | 跑完页面所有实验并写出 `results.json` |
| `make_figures.py` | 生成失败案例的局部裁切和 Gram 矩阵图 |
| `make_web.py` | 从实验 JPG 生成页面用 WebP/AVIF（Pillow，可复现） |
| `quantize_demo_models.py` | 把 `demo/models/` 的 ONNX 模型量化为 `demo/models_q/` 的 int8 版本（可选） |
| `results.json` | 每次实验的配置、损失、耗时和显存 |
| `assets/img/` | 输入图、生成图、过程帧、图表；JPG 是原图，WebP/AVIF 由 `make_web.py` 生成 |
| `source/` | 内容图与风格参考原图 |
| `run_meta/` | 每次实验的原始记录（复现用） |

## 环境

- Python 3.12.10
- PyTorch 2.9.1+cu130（本页记录：RTX 5060 Laptop 8GB）
- torchvision 0.24.1+cu130
- Pillow 12.3.0
- NumPy 2.3.5

CPU 也能跑。代码会自动选择 CUDA，没有 GPU 时退回 CPU；但每张图需要重新做 300 次 VGG 前向/反向，CPU 会慢很多。

```bash
# 本页记录的 CUDA 13.0 环境
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu130
# CPU 环境
pip install -r requirements.txt
```

`make_web.py` 需要支持 AVIF 的 Pillow（本页用 12.3.0）；不需要 AVIF 时可以加 `--no-avif`。

## 浏览器演示

第 6 节的上传演示在浏览器里运行 ONNX Runtime Web，模型来自 ONNX Model Zoo 的 fast-neural-style，现用 int8 量化版，约 1.7 MB/个（用 `python quantize_demo_models.py` 可从 `demo/models/` 重新生成）。`demo/models/` 是未量化原模型，`demo/models_q/` 是页面优先加载的量化模型，`demo/ort/` 是运行时。

ONNX Runtime 的 JS、wasm 和模型都只在第一次点击（或悬停/聚焦按钮）后才加载。JS 约 0.55 MB，wasm 约 9.55 MB，所以首次运行环境约 10 MB；每个画风另有 1.7 MB 模型，**换画风时首次会再下载对应模型**。同一画风缓存后单次生成不再请求服务器。图片只在本机 canvas 中处理，不会上传。JS、wasm 和模型都优先走 jsDelivr，失败时回退到 GitHub Pages；JS 单次加载 20 秒超时，wasm 60 秒、模型 30 秒，CDN 无响应时不会一直等。

页面的展示图同时保留 JPG 原图和网页用压缩版：结果区用 480×360 WebP，点开是 480×360 JPG 原图；首屏两张优先用 AVIF、WebP 回退；其余用 WebP 延迟加载。`make_web.py` 负责生成这些 WebP/AVIF。

## 单张图

```bash
python style_transfer.py --content source/tuebingen.jpg --style source/candy.jpg --out output.jpg --iterations 300 --style-weight 500000
```

其他开关：

```bash
--content-layer relu4_2
--style-layers relu1_1,relu2_1,relu3_1,relu4_1,relu5_1
--init content        # 或 noise
--optimizer lbfgs     # 或 adam
--preserve-color      # 先把风格图的均值/方差匹配到内容图
--device cpu          # 或 auto / cuda
```

风格混合（两份 Gram 矩阵按 λ 加权）：

```python
from style_transfer import NSTConfig, run_transfer

cfg = NSTConfig(iterations=300, style_weight=5e5)
run_transfer(
    "source/tuebingen.jpg", "source/candy.jpg", "mix.jpg", cfg,
    extra_style_path="source/mosaic.jpg", mix_lambda=0.5,
)
```

## 页面上的实验

```bash
python experiments.py --stage sources    # 准备网页用 JPG
python experiments.py --stage gallery    # 4 × 4 张结果
python experiments.py --stage trace      # 过程帧和损失记录
python experiments.py --stage weights    # β = 1e4, 1e5, 5e5, 2e6
python experiments.py --stage content_layers
python experiments.py --stage style_layers --force  # 三组都 Adam，每层 1e5
python experiments.py --stage mix        # Candy + Mosaic
python experiments.py --stage all        # 全部重跑
python make_web.py                      # 重新生成 WebP/AVIF
python quantize_demo_models.py --overwrite  # 重新生成 int8 ONNX 模型（可选）
```

已存在的图会跳过；加 `--force` 强制重跑。`style_layers` 对照保持每层风格权重 1×10⁵：五层总 β=5×10⁵，两层总 β=2×10⁵，这样比较层的位置时每层强度一致。三组对照都改用 Adam（lr=0.02，300 步），因为 L-BFGS 在深层组跑到 150 步附近会线搜索发散；主结果仍用 L-BFGS。

## 结果与边界

- 风格权重 β 越大，颜色和笔触越强，内容损失也随之上升。β=5×10⁵ 是看图选的，不是最优化出来的。
- 风格层对照三组都用 Adam，每层风格权重固定 1×10⁵，总 β 随层数变（五层 5×10⁵，两层 2×10⁵）。浅层组（relu1_1+relu2_1）保留更多屋顶和窗框、笔触细碎；五层组阴影更深、笔触更长；深层组（relu4_1+relu5_1）颜色更近原图，碎笔触和天空/水面漩涡更醒目。L-BFGS 在深层组跑到 150 步附近会发散，所以这组对照与主结果的优化器不同，不能把差别只归因于层的位置。
- 内容层越深，允许的局部变形越大。
- 失去的东西也很具体：窗户框、胡须、眼睛高光会被纹理改写。Gram 只约束统计量，它不知道“海浪不该长在脸上”。
- 没有计算 LPIPS、FID 或 ArtFID，也没有人工评分。训练损失不是审美分数。
- 所有结果固定随机种子 0，每个组合只跑一次，没有做多种子重复和误差统计。
- 内容图来自 Wikimedia Commons；两张照片是 CC BY-SA 3.0，其余为公有领域。风格参考图取自 fast-neural-style 示例（pytorch/examples）。页面来源一节有逐张署名，内容图链接到 Wikimedia Commons。
- 风格图权利状况：**Udnie** 是 Francis Picabia 1913 年的《Udnie (Young American Girl, The Dance)》，已进入公有领域；**Rain Princess** 可识别为 Leonid Afremov 的作品，版权归作者/权利人，本页未取得额外授权；**Candy** 与 **Mosaic** 的上游作者和许可无法确认。四张图仅用于课程作业展示，公开分发、改编或商用前请自行确认授权或替换。ONNX Model Zoo 的模型文件标注 BSD-3-Clause，但不改变风格图本身的权利状况。

## 参考

- 课程页面：<https://zhumy.github.io/Introduction_to_Artificial_Intelligence/>
- Gatys, Ecker & Bethge (2015), *A Neural Algorithm of Artistic Style*：<https://arxiv.org/abs/1508.06576>
- Gatys, Ecker & Bethge (2016), *Image Style Transfer Using Convolutional Neural Networks* (CVPR)
- Johnson, Alahi & Fei-Fei (2016), *Perceptual Losses for Real-Time Style Transfer and Super-Resolution* (ECCV)：<https://arxiv.org/abs/1603.08155>
- Ulyanov et al. (2016), *Texture Networks* (ICML)：<https://arxiv.org/abs/1603.03417>
- Huang & Belongie (2017), *Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization* (ICCV)：<https://arxiv.org/abs/1703.06868>
- Deng et al. (2022), *StyTr2: Image Style Transfer with Transformers* (CVPR)：<https://arxiv.org/abs/2105.14576>
- Chung et al. (2024), *Style Injection in Diffusion* (CVPR)：<https://openaccess.thecvf.com/content/CVPR2024/papers/Chung_Style_Injection_in_Diffusion_A_Training-free_Approach_for_Adapting_Large-scale_CVPR_2024_paper.pdf>
- He et al. (2026), *StyleGallery: Training-free and Semantic-aware Personalized Style Transfer from Arbitrary Image* (CVPR)：<https://openaccess.thecvf.com/content/CVPR2026/papers/He_StyleGallery_Training-free_and_Semantic-aware_Personalized_Style_Transfer_from_Arbitrary_Image_CVPR_2026_paper.pdf>
- pytorch/examples, *fast_neural_style*：<https://github.com/pytorch/examples/tree/main/fast_neural_style>
- ONNX Model Zoo, *Fast Neural Style Transfer*（模型页标注 BSD-3-Clause）：<https://github.com/onnx/models/tree/main/validated/vision/style_transfer/fast_neural_style>
