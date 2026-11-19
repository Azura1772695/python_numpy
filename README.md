# Project 1: NumPy Image Encoder

GitHub：<https://github.com/Azura1772695/python_numpy>

## 1. 实验目的

本项目使用 NumPy 完成 OpenCLIP ViT-B-32 图像编码器的前向计算。输入图片经过预处理、patch 切分、token 嵌入和 12 层 Transformer 后，输出一个 512 维的图像特征向量。本项目只进行前向计算，不训练模型。

## 2. 代码基础

项目的基础代码、模型参数、测试图片和检查脚本由课程提供。我完成了 `image_encoder.py` 中的 6 个 TODO，其他文件主要用于加载数据、图像预处理和结果检查。

完成的内容如下：

1. 将输入图片切分为 49 个 `32x32` patch。
2. 将 768 维特征拆分为 12 个 attention head。
3. 计算注意力分数、value 加权、head 合并和输出投影。
4. 完成 Transformer block 的 MLP 和两次残差连接。
5. 完成 patch 投影、CLS token 拼接和位置编码。
6. 选择 CLS token，完成 post-LayerNorm、512 维投影和单位向量归一化。

## 3. 实验环境

本次运行使用的环境为：

```text
macOS
Python 3.11.3
NumPy 2.4.6
Pillow 12.3.0
imageio 2.38.2
```

依赖安装命令：

```bash
python3 -m pip install -r requirements.txt
```

## 4. 数据文件

课程附件中包含以下两个大文件：

```text
weights/image_encoder.npz
assets/reference_outputs.npz
```

运行时将它们分别放在 `weights/` 和 `assets/` 目录。两个文件已加入 `.gitignore`，没有上传到 GitHub。

课程提供的 10 张测试图片位于：

```text
assets/images/
```

## 5. 输入和输出

输入图片经过预处理后为 `float32` 数组：

```text
[B, 3, 224, 224]
```

编码过程中的主要形状变化为：

```text
[B,3,224,224]
-> [B,49,3072]
-> [B,50,768]
-> [B,50,768]
-> [B,512]
```

其中 `B` 表示图片数量。最终输出为 `[B,512]`，每一行都经过 L2 归一化。

## 6. 运行记录

运行全部检查：

```bash
python3 check.py --stage all
```

处理课程提供的 10 张图片：

```bash
python3 run.py --output output_tokens.npz
```

终端输出：

```text
Saved (10, 512) to output_tokens.npz
```

处理指定图片：

```bash
python3 run.py \
  --images path/to/image1.jpg path/to/image2.jpg \
  --output my_tokens.npz
```

## 7. 检查结果

`check.py` 的完整检查结果如下：

| 阶段 | 输出形状 | 最大绝对误差 |
| --- | ---: | ---: |
| preprocess | `(10,3,224,224)` | `0.000e+00` |
| patches | `(2,49,3072)` | `0.000e+00` |
| tokens | `(2,50,768)` | `0.000e+00` |
| block0 | `(2,50,768)` | `7.540e-06` |
| last_tokens | `(2,50,768)` | `4.387e-05` |
| output | `(10,512)` | `6.780e-07` |
| batch | `(3,512)` | `4.619e-07` |

所有阶段均通过检查。

## 8. 额外图片测试

我另外选取了两张本地 JPEG 图片进行测试，原始尺寸分别为 `1600x1059` 和 `1080x715`。两张图片没有加入仓库。

运行结果：

```text
output shape: (2, 512)
dtype: float32
finite: True
vector norms: 0.99999994, 0.99999994
cosine similarity: 0.627423
```

两张不同尺寸的图片都能正常完成预处理和编码。

## 9. 输出文件读取

```python
import numpy as np

with np.load("output_tokens.npz", allow_pickle=False) as data:
    ids = data["ids"]
    output = data["output_tokens"]

    print("ids:", ids)
    print("shape:", output.shape)
    print("dtype:", output.dtype)
    print("finite:", np.isfinite(output).all())
    print("norms:", np.linalg.norm(output, axis=1))
```

## 10. 文件结构

```text
image_encoder.py       图像编码器实现
helpers.py             LayerNorm、GELU 和其他数值函数
preprocess_image.py    图像预处理
runtime.py             加载图片和模型参数
check.py               分阶段数值检查
run.py                 程序运行入口
config.json            模型配置
requirements.txt       Python 依赖
assets/images/         课程测试图片
```

## 11. 实现记录

- patch 内部按照 `C,H,W` 顺序展开。
- attention 和 MLP 权重保存为 `[out,in]`，矩阵乘法时使用 `weight.T`。
- 计算注意力分数时，`k` 使用 `np.swapaxes(k, -1, -2)` 交换最后两个轴。
- 每个 Transformer block 包含两次残差相加。
- `visual.proj` 的形状为 `[768,512]`，投影时直接使用。
- 教师参考输出只在 `check.py` 中用于数值比较。

功能实现分别保存在以下提交中：

```text
cde33a2 feat: implement image patchification
73a22b9 feat: split attention features into heads
cf1be9a feat: implement multi-head attention
a07174a feat: implement transformer block
9bba166 feat: implement image token embedding
26f3538 feat: implement final image projection
```
