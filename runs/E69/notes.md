# PSC6K 官方划分和 ViT-S/14 权重已在 160 上读通

**摘要**

CMRW 照片–草图复现使用 PSC6K 的官方划分。本次将划分、Sketchy 图像和 DINOv2 权重补齐到共享存储。160 的训练环境完整解码了 83,814 张图像，并成功读取权重。训练划分有 65,064 对，测试划分有 6,250 对，每对含 8 个对应关键点。文件路径与 SHA-256 收在[输入清单](extra/input-manifest.json)。

**引言**

PSC6K 单独发布照片与草图的图对清单和关键点，清单里的相对路径指向 Sketchy 图像。复现需要把两份发布配在一起才能直接使用官方划分。训练和评测还需要同一个无 registers 的 DINOv2 ViT-S/14 预训练骨干。 [PSC6K 官方发布说明](https://github.com/cogtoolslab/photo-sketch-correspondence/blob/afc48da1ace25d39ab0bfa7899fdb35f0ed1f478/PSC6K_Benchmark_README.md) · [DINOv2 官方模型表](https://github.com/facebookresearch/dinov2#pretrained-models)

**方法**

*入库。* 在 154 上经工位机代理下载 PSC6K 官方 `PSC6K.zip`（包内文件标为 2023-08-19）、Sketchy `rendered_256x256.7z` 及 Meta 发布的 `dinov2_vits14_pretrain.pth`。标注 ZIP 的 MD5 与 S3 对象 ETag 一致，从中解出四份原始 CSV。四份 CSV 都使用 `tx_000100000000` 这一版图像，因此用 7-Zip 解出该版本的照片和草图并核验解包校验和。共享盘保留完整归档。图像包从 `256x256/` 开始，入库时补上 CSV 路径中的 `rendered_256x256/` 外层目录。 [PSC6K.zip](https://photo-sketch-correspondence-6k.s3.amazonaws.com/PSC6K.zip) · [Sketchy 图像包](https://drive.google.com/file/d/1z4--ToTXYb0-2cLuUWPYM5m7ST7Ob3Ck/view) · [ViT-S/14 权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)

*读取校验。* 在 160 的 `/opt/envs/loftr` 环境核对两种 CSV 表示的图对、翻转标记及关键点，用 Pillow 完整解码每个不同的图像路径，并检查图像尺寸。权重通过 `torch.load(..., map_location="cpu", weights_only=True)` 读取，检查 patch 大小、特征维度、Transformer 层数及 registers。路径以 `/remote-home/xufang/YGC` 为共同前缀。

| 用途 | 共享路径 |
|---|---|
| 图像根目录，拼接 CSV 的照片或草图路径 | `dataset/PSC6K/sketchy/` |
| 划分与测试关键点 | `dataset/PSC6K/annotations/{train,test}_pairs_{ps,st}.csv` |
| 发布归档 | `dataset/PSC6K/{PSC6K.zip,rendered_256x256.7z}` |
| DINOv2 权重 | `weights/torch_home/hub/checkpoints/dinov2_vits14_pretrain.pth` |

**结果**

*官方测试划分的 6,250 对各有 8 个对应关键点。* 两个划分均覆盖 125 类。训练的 photo–sketch CSV 每对各含一行原图和一行水平翻转设置。source–target CSV 另外展开两个方向，两个方向的图对、翻转标记和测试坐标均与 photo–sketch 版本一致。

| 划分 | 唯一图对 | 照片 | 草图 | photo–sketch 行数 | source–target 行数 | 每图对关键点 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 65,064 | 11,250 | 65,064 | 130,128 | 260,256 | — |
| Test | 6,250 | 1,250 | 6,250 | 6,250 | 12,500 | 8 |

*160 完整解码了划分所引用的全部图像。* 12,500 张照片与 71,314 张草图均为 256×256 RGB。按文件路径比较，训练和测试之间的照片、草图均无重叠。

*共享权重可在 160 的训练环境加载。* 检查点为 88,283,115 字节，含 12 层 Transformer，patch 为 14×14，特征维度为 384，无 registers。SHA-256 为 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`。

**讨论**

上述检查覆盖官方划分的图像读取、关键点结构和预训练权重加载。官方测试的 8 个点是每个图对的汇总对应点，合计 50,000 个。模型训练和双向 PCK 由复现票记录。 [CMRW 复现 #329](https://github.com/Guochu0-0/moon-exp/issues/329)
