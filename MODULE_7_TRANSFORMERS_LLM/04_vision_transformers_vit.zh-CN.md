# 视觉 Transformer（ViT）

> **学习目标**
> - 理解如何将图像处理成一维 Transformer 序列
> - 对比 ViT 与普通 CNN 的计算特征
> - 分析图像分块对延迟、带宽的硬件影响

---

## 1. 连接文本与视觉

模块 3 介绍，CNN 曾长期作为计算机视觉标准。它有很强的**归纳偏置**：滑动图像，利用空间局部性（邻近像素相关）和平移不变性（狗在左上或右下仍是狗）。

Transformer 没有这种原生滑动窗口，把内容视为一维词元序列。

2020 年 Google 研究者提出**视觉 Transformer（ViT）**，问题是：*能否把图像当作由词组成的句子？*

---

## 2. 图像分块：把像素当作词

二维图像送入一维语言 Transformer 前需先“词元化”。不能每像素一个词元，因为 224×224 约 50,000 长序列的 O(N²) 注意力太大。

ViT 因此使用**图像分块（Patchification）**：
1. 将 224×224 图切为不重叠的 16×16 图像块。
2. 共 (224/16)² = 14×14 = 196 块。
3. 每个 16×16×3 RGB 块展平为长 768 的向量。
4. 196 向量如 196 个“词”，送进 Transformer。

**硬件现实：**
分块本质是存储重排。从整图取 16×16 块涉及非连续访问，可能降低缓存利用率。高效硬件可用专门 **DMA（直接存储访问）**引擎从 DRAM 聚集图像块并流送至 SRAM，原文形容为单周期完成。

```mermaid
flowchart LR
    subgraph Image processing
        IMG[/"224x224x3 Image"/] -->|Grid slice| PATCH["14x14 Grid of Patches"]
        PATCH -->|Flatten| VEC["196 vectors of length 768"]
    end
    
    subgraph Transformer
        VEC -->|Add Position Embeddings| TRAN["Standard Transformer<br/>(Q,K,V Attention)"]
    end
    
    TRAN --> |"CLS Token"| OUT[/"Classification: 'Dog'"/]
    
    style TRAN fill:#E91E63,color:#fff
```

### 代码示例：模拟分块

```python
import numpy as np

def patchify(image, patch_size=16):
    """Reshape a 2D image into 1D patches."""
    H, W, C = image.shape
    # 1. Split into grid
    patches = image.reshape(H // patch_size, patch_size, 
                            W // patch_size, patch_size, C)
    
    # 2. Swap axes to bring patch pixels together
    patches = patches.transpose(0, 2, 1, 3, 4)
    
    # 3. Flatten each patch into a 1D vector (P*P*C)
    num_patches = (H // patch_size) * (W // patch_size)
    patch_dim = patch_size * patch_size * C
    flat_patches = patches.reshape(num_patches, patch_dim)
    
    return flat_patches

# Simulation: 224x224 RGB image
image = np.random.rand(224, 224, 3)
p_vecs = patchify(image)

print(f"Original Shape: {image.shape}")
print(f"Number of Patches: {p_vecs.shape[0]}")
print(f"Vector Length per Patch: {p_vecs.shape[1]}")
```

---

## 3. 硬件特征：CNN 与 ViT

硬件为何关心软件使用哪一种？因为性能特征差异很大。

### CNN：局部、稠密计算
- **高数据复用**：同一滑动滤波器跨整图使用，缓存局部性好。
- **稀疏激活**：ReLU 后许多值为零，可像 Eyeriss 一样压缩。
- **延迟**：可做到很低，适合边缘设备。

### ViT：全局、存储密集
- **大量参数**：原文称通常比同类 CNN 多 3～10 倍，初始权重读取可能占满带宽。
- **稠密注意力矩阵**：196×196 矩阵直接关联图像远处区域，无需滑动。
- **批处理**：在大型 TPU 集群上大批次扩展良好，受计算限制；手机单图处理则可能受权重读取影响。

### 哪个更好？

数据少时，CNN 的局部归纳偏置有帮助；海量数据（数十亿图片）下，ViT 可因**扩展规律**取得优势。
原文认为 CNN 局部窗口存在收益递减，而 ViT 的全局注意力可学习远距离关系，前提是硬件可承担权重带宽。

---

## 4. 例题：CNN 与 ViT 的计算强度

估算标准 224×224×64 特征图上单层运算。

**情境 A：3×3 CNN**
- 每滤波器 3×3×64 = 576 权重。
- 乘法数 224×224×64×576 ≈ **18 亿，原文记作 FLOPs**。
- **硬件特征**：高复用，同一组 576 权重用于约 50,000 位置。

**情境 B：16×16 分块的 ViT 自注意力**
- N=196，头维度 d=768。
- 注意力矩阵乘法：$2N^2d=2×196^2×768\approx\mathbf{5900万}$，原文记作 FLOPs。
- 投影：$3Nd^2=3×196×768^2\approx\mathbf{3.46亿}$。
- **合计约 4 亿**。

**原文结论**：标准分辨率下 ViT 运算反而比稠密 CNN 少，但权重大、空间复用少，等待 DRAM 会让硬件感到“更重”。

---

## 核心要点

- **ViT** 将不重叠图像块当作离散词元，把语言 Transformer 应用于图像。
- **分块**降低 N，如 196，避免 O(N²) 注意力压垮硬件。
- CNN 局部、复用高，适合边缘；ViT 直接计算全局关系，但可能需要较大权重带宽。

---

## 练习题

### 题目 1：分块数学

> **背景**：卫星图像加速器的 ViT 输入 1024×1024×3 RGB。注意力 S=QKᵀ 的专用 SRAM 限 12 MB，FP16 每元素 2 字节。
>
> **任务**：能否用标准 16×16 块？若不能，最小方形 P×P 应多大，才使 N×N 注意力放下？

<details>
<summary><b>解答</b></summary>

**步骤 1：测试 16×16。**
- N=(1024/16)² = 4096 块。
- N²=16,777,216 元素。
- FP16 占 **33.5 MB**。
- **不能**，超过 12 MB，需更大图像块减少 N。

**步骤 2：允许的最大序列。**
- 原文采用 12×1024² = 12,582,912 字节。
- 元素上限 6,291,456。
- $N\le\sqrt{6291456}\approx\mathbf{2508}$。

**步骤 3：转成 P。**
- $N=1024^2/P^2=1,048,576/P^2$。
- 要求 N≤2508。
- $P^2\ge418.09$，$P\ge\mathbf{20.44}$。
- 块大小取整数，若再要求为 2 的幂，向上取。
- **32×32** 时 N=1024，矩阵 1024²×2 = **2.09 MB**，满足要求。

</details>

### 题目 2：归纳偏置与数据规模

> **背景**：工业缺陷检测选择 CNN（ResNet）或 ViT。
>
> **任务**：
> - (a) 只有 1000 张训练图时，哪种更可能准确？[1]
> - (b) 原文为何认为即使增加大量图像，CNN 准确率仍有较低“上限”？[1]

<details>
<summary><b>解答</b></summary>

**(a)** **CNN**。少数据时，局部结构的归纳偏置提供有用提示；缺乏空间先验的 ViT 更易过拟合，难从 1000 图学到有效模式。

**(b)** 原文归因于**局部感受野**。3×3 核要理解左上与右下关系，需跨多层传递，可能丢失细节；ViT 第一层就能连接不同图像块，具有强大全局建模能力。

</details>

---

译注：ViT 通常还包括可学习投影、位置编码和可选分类词元，不只是直接送原始展平向量。DMA 不保证整块单周期传完。CNN 深层感受野可覆盖全图，“不能看见全局”和绝对准确率上限不成立；模型表现依赖架构、数据与预训练。例题计算混用 MAC、乘法与 FLOPs，且比较不同维度模型，不能推广成普遍优劣。题目 1 若不要求 2 的幂或整除，P=21 已满足简化不补边公式；要求 P 整除 1024 时最小可用值为 32。实际还需考虑头数、额外词元和缓冲。第 1 题折叠闭合已补齐。

[← 上一章：KV 缓存](03_kv_cache_inference.zh-CN.md) | [下一章：Groq LPU 与未来 →](05_groq_lpu_and_future.zh-CN.md)

[English](04_vision_transformers_vit.md)
