# CNN 架构与数据复用

> **学习目标**
> - 端到端分析完整 CNN（LeNet-5），计算每层尺寸和运算量
> - 理解最大/平均池化、展平和全连接层
> - 掌握数据复用原则，理解它为何比原始计算速度更重要
> - 识别卷积中可复用的数据，并据此指导硬件设计

---

## 1. 构建完整 CNN

你已学习卷积、MAC、数值表示等独立操作。现在把它们组合成完整的**卷积神经网络**，观察数据从输入到分类结果的流动。

> **类比**：构建 CNN 如同工厂流水线。原料（图像）从一端进入，经过多个工位（层），依次提取粗特征（边缘）、细特征（纹理）、高层特征（形状），最后质检员（分类器）宣布产品是什么。

```mermaid
flowchart LR
    A["📷 Input<br/>Image"] --> B["🔍 Conv<br/>+ ReLU"]
    B --> C["📉 Pool"]
    C --> D["🔍 Conv<br/>+ ReLU"]
    D --> E["📉 Pool"]
    E --> F["📋 Flatten"]
    F --> G["🧠 FC"]
    G --> H["📊 Output<br/>Classes"]
    
    style A fill:#2196F3,color:#fff
    style B fill:#FF9800,color:#fff
    style D fill:#FF9800,color:#fff
    style H fill:#4CAF50,color:#fff
```

---

## 2. CNN 的层类型

### 2.1 卷积与激活

卷积已详细介绍。每次卷积后应用**激活函数**，最常见是 **ReLU（修正线性单元）**：

```
ReLU(x) = max(0, x)
```

ReLU 将所有负数置零，硬件实现很简单，只需检查符号位：

```mermaid
flowchart LR
    IN["Input<br/>value"] --> CHECK{"Sign bit<br/>= 1?"}
    CHECK -->|"Negative"| ZERO["Output: 0"]
    CHECK -->|"Positive"| PASS["Output: input"]
    
    style ZERO fill:#E53935,color:#fff
    style PASS fill:#4CAF50,color:#fff
```

**硬件成本**：基本为零，只有符号位控制的一个 MUX，无需乘法器或加法器。

### 2.2 池化

池化在保留重要特征的同时**减少空间尺寸**，有两个目的：
1. 减少后续层运算量
2. 提供一定的平移不变性

**最大池化**，最常见：

```
Input patch:    Output:
┌─────────┐
│ 3  7 │
│ 2  8 │   →   8  (maximum value)
└─────────┘
```

**平均池化**：

```
Input patch:    Output:
┌─────────┐
│ 3  7 │
│ 2  8 │   →   5  (average: (3+7+2+8)/4)
└─────────┘
```

2×2 窗口、步长 2 时：
- 输入 H × W → 输出 H/2 × W/2
- 各空间维度减半
- 通道数不变

**硬件成本**：最大池化只需**比较器**，无需乘法器；平均池化需加法器和除法器，当池化元素数为 2 的幂时可用移位代替除法。

### 2.3 展平

展平把三维特征图转换为一维向量：

```
Feature map: 4×4×64 (1,024 total values)
    ↓
Flattened vector: [v₁, v₂, v₃, ..., v₁₀₂₄]
```

**硬件成本**：无计算，只是重新解释存储寻址方式。

### 2.4 全连接（FC）层

全连接层通过权重矩阵将每个输入连接至每个输出：

```
output = weights × input + bias
```

这是标准矩阵向量乘法，正是前面研究的 MAC 密集操作。

```mermaid
flowchart LR
    subgraph FC["Fully Connected Layer"]
        I1["in₁"] --> |"w₁₁"| O1["out₁"]
        I1 --> |"w₂₁"| O2["out₂"]
        I2["in₂"] --> |"w₁₂"| O1
        I2 --> |"w₂₂"| O2
        I3["in₃"] --> |"w₁₃"| O1
        I3 --> |"w₂₃"| O2
    end
    
    style O1 fill:#4CAF50,color:#fff
    style O2 fill:#4CAF50,color:#fff
```

---

## 3. LeNet-5：完整示例

LeNet-5 是用于手写数字识别的经典 CNN。下面逐层分析它。

```mermaid
flowchart LR
    A["Input<br/>28×28×1"] -->|"Conv 5×5<br/>6 filters"| B["24×24×6"]
    B -->|"MaxPool<br/>2×2"| C["12×12×6"]
    C -->|"Conv 5×5<br/>16 filters"| D["8×8×16"]
    D -->|"MaxPool<br/>2×2"| E["4×4×16"]
    E -->|"Flatten"| F["256"]
    F -->|"FC"| G["120"]
    G -->|"FC"| H["84"]
    H -->|"FC"| I["10<br/>(digits 0-9)"]
    
    style A fill:#2196F3,color:#fff
    style I fill:#4CAF50,color:#fff
```

### 逐层分析

| 层 | 输入 | 操作 | 输出 | MAC | 参数 |
|:------|:------|:----------|:-------|:-----|:-----------|
| Conv1 | 28×28×1 | 5×5，6 滤波器，S=1 | 24×24×6 | 24²×25×1×6 = **86,400** | 5×5×1×6+6 = **156** |
| Pool1 | 24×24×6 | 最大池化 2×2 | 12×12×6 | 0，仅比较 | 0 |
| Conv2 | 12×12×6 | 5×5，16 滤波器，S=1 | 8×8×16 | 8²×25×6×16 = **153,600** | 5×5×6×16+16 = **2,416** |
| Pool2 | 8×8×16 | 最大池化 2×2 | 4×4×16 | 0 | 0 |
| 展平 | 4×4×16 | 重塑形状 | 256 | 0 | 0 |
| FC1 | 256 | 全连接 → 120 | 120 | 256×120 = **30,720** | 256×120+120 = **30,840** |
| FC2 | 120 | 全连接 → 84 | 84 | 120×84 = **10,080** | 120×84+84 = **10,164** |
| FC3 | 84 | 全连接 → 10 | 10 | 84×10 = **840** | 84×10+10 = **850** |

### 汇总

```
Total MACs:       281,640
Total Parameters: 44,426
```

**关键观察**：卷积层主导**计算**，占 MAC 的 86%；全连接层主导**参数**，占权重的 94%。这是 CNN 硬件设计的基本矛盾：

```mermaid
pie title Where the Work Goes (LeNet-5)
    "Conv Layers (MACs)" : 240000
    "FC Layers (MACs)" : 41640
```

```mermaid
pie title Where the Memory Goes (LeNet-5)
    "Conv Layers (Params)" : 2572
    "FC Layers (Params)" : 41854
```

---

## 4. 数据复用原则

### 为何重要

前一章练习题 3 中，我们发现：**即使使用 INT8，存储访问也会消耗总能量的 86～99%**。乘法器空闲等待数据。

这是所有加速器设计的核心挑战。解决方案是**数据复用**：每项取出的数据在丢弃前尽量多用。

> **类比**：做一顿大餐时，10 道菜都需要盐。盐在储藏室（片外存储），你可以走 10 趟，也可取一次放在台面（本地缓冲）供全部菜使用。聪明的厨师会复用，硬件设计者也一样。

### 卷积中的复用

考虑滤波器 [w₁,w₂,w₃] 滑过输入 [a,b,c,d,e] 的一维卷积：

```
Step 1: output₁ = w₁·a + w₂·b + w₃·c
Step 2: output₂ = w₁·b + w₂·c + w₃·d
Step 3: output₃ = w₁·c + w₂·d + w₃·e
```

注意以下模式：

**滤波器权重**在所有位置复用：
- w₁ 在第 1、2、3 步使用，**复用因子 3**，即输出位置数

**输入值**在重叠窗口复用：
- `b` 在第 1、2 步使用
- `c` 在第 1、2、3 步使用
- `d` 在第 2、3 步使用

```mermaid
flowchart TD
    subgraph reuse["Data Reuse in 1D Convolution"]
        direction LR
        
        subgraph S1["Step 1"]
            A1["a"] --> M1["×w₁"]
            B1["b"] --> M2["×w₂"]
            C1["c"] --> M3["×w₃"]
        end
        
        subgraph S2["Step 2"]
            B2["b"] --> M4["×w₁"]
            C2["c"] --> M5["×w₂"]
            D1["d"] --> M6["×w₃"]
        end
        
        subgraph S3["Step 3"]
            C3["c"] --> M7["×w₁"]
            D2["d"] --> M8["×w₂"]
            E1["e"] --> M9["×w₃"]
        end
    end
    
    B1 -.- B2
    C1 -.- C2
    C2 -.- C3
    D1 -.- D2
    
    style S1 fill:#2196F3,color:#fff
    style S2 fill:#FF9800,color:#fff
    style S3 fill:#4CAF50,color:#fff
```

### 扩展到二维：PE 阵列

5×5 输入上的 3×3 卷积可把 9 个处理单元（PE）组织成 3×3 网格：

```
PE Array (3×3):

  ┌────────┬────────┬────────┐
  │  PE₁₁  │  PE₁₂  │  PE₁₃  │  ← Handles rows 1,2,3 of input
  ├────────┼────────┼────────┤
  │  PE₂₁  │  PE₂₂  │  PE₂₃  │  ← Handles rows 2,3,4 of input
  ├────────┼────────┼────────┤
  │  PE₃₁  │  PE₃₂  │  PE₃₃  │  ← Handles rows 3,4,5 of input
  └────────┴────────┴────────┘
```

**这种组织中的复用机会：**

1. **滤波器复用（水平方向）**：每行 PE 共享同一滤波器行。PE₁₁、PE₁₂、PE₁₃ 都使用滤波器第 1 行，因而水平广播。
2. **输入复用（对角方向）**：PE 组的输入行重叠。输入第 2、3 行用于第一、第二 PE 行；第 3、4 行用于第二、第三 PE 行，因此在 PE 行间对角转发。
3. **部分和累加（垂直方向）**：结果向上传递，跨卷积核行求和。

```mermaid
flowchart TD
    subgraph flows["Data Flow in 3×3 PE Array"]
        direction LR
        W["Filter Weights"] -->|"Broadcast<br/>horizontally"| PE["PE Array<br/>3×3"]
        I["Input Rows"] -->|"Relay<br/>diagonally"| PE
        PE -->|"Accumulate<br/>vertically"| OUT["Output<br/>Feature Map"]
    end
    
    style W fill:#FF9800,color:#fff
    style I fill:#2196F3,color:#fff
    style OUT fill:#4CAF50,color:#fff
```

### 量化收益

无复用（朴素方法）：

```
Every MAC fetches 2 operands from memory.
Total memory accesses = 2 × Total MACs
```

有复用（智能硬件）：

```
Each weight fetched once, reused across all output positions.
Each input fetched once, reused across overlapping windows.
Memory accesses ≈ (unique weights) + (unique inputs) << 2 × MACs
```

5×5 输入、3×3 核，共 9 个输出位置，每个 9 MAC，总计 81 MAC：

| 方法 | 存储访问 | MAC | 每 MAC 访问比 |
|:---------|:----------------|:-----|:-----------------|
| 无复用 | 162，每 MAC 2 次 | 81 | 2.0 |
| 仅权重复用 | 9 + 81 = 90 | 81 | 1.11 |
| 完全复用 | 9 + 25 = 34 | 81 | **0.42** |

完全复用比朴素方法减少 **4.8 倍**存储流量。

---

## 5. 预览：数据流策略

组织 PE 阵列中数据移动的方式定义了加速器的**数据流**。模块 4 将深入三种基本策略：

| 数据流 | PE 内驻留内容 | 移动内容 | 使用者 |
|:---------|:-------------------|:-----------|:--------|
| **权重驻留** | 权重加载一次后复用 | 输入与部分和流过 | Google TPU、NVDLA |
| **输出驻留** | 部分和原地累加 | 权重与输入流入 | ShiDianNao |
| **行驻留** | 三类数据均局部复用 | 优化的转发模式 | Eyeriss |

> **关键认识**：没有唯一“最佳”数据流。最优选择取决于层尺寸、片上容量和具体 CNN 架构，因此许多现代加速器支持**可配置数据流**。

---

## 6. 代码示例：CNN 推理模拟器

```python
import numpy as np

def relu(x):
    """ReLU activation: max(0, x)"""
    return np.maximum(0, x)

def max_pool_2d(feature_map, pool_size=2):
    """2×2 max pooling with stride 2."""
    h, w, c = feature_map.shape
    out_h, out_w = h // pool_size, w // pool_size
    output = np.zeros((out_h, out_w, c))
    
    for i in range(out_h):
        for j in range(out_w):
            patch = feature_map[i*pool_size:(i+1)*pool_size,
                               j*pool_size:(j+1)*pool_size, :]
            output[i, j, :] = patch.max(axis=(0, 1))
    
    return output

def conv2d_manual(input_map, kernels, bias, stride=1, padding=0):
    """Manual 2D convolution (no framework dependency)."""
    if padding > 0:
        input_map = np.pad(input_map, 
                          ((padding, padding), (padding, padding), (0, 0)),
                          mode='constant')
    
    h, w, c_in = input_map.shape
    k, _, _, c_out = kernels.shape  # (K, K, C_in, C_out)
    
    out_h = (h - k) // stride + 1
    out_w = (w - k) // stride + 1
    output = np.zeros((out_h, out_w, c_out))
    
    mac_count = 0
    for m in range(c_out):          # Each output filter
        for i in range(out_h):      # Output rows
            for j in range(out_w):  # Output columns
                patch = input_map[i*stride:i*stride+k,
                                 j*stride:j*stride+k, :]
                output[i, j, m] = np.sum(patch * kernels[:, :, :, m]) + bias[m]
                mac_count += k * k * c_in
    
    return output, mac_count

# === LeNet-5 Inference Pipeline ===
np.random.seed(42)

# Create a random "digit" image (28×28, grayscale)
image = np.random.randn(28, 28, 1).astype(np.float32)

print("=== LeNet-5 Forward Pass ===\n")
total_macs = 0

# Layer 1: Conv 5×5, 6 filters
w1 = np.random.randn(5, 5, 1, 6).astype(np.float32) * 0.1
b1 = np.zeros(6)
out, macs = conv2d_manual(image, w1, b1)
out = relu(out)
total_macs += macs
print(f"Conv1:    {image.shape} → {out.shape}  |  {macs:>10,} MACs")

# Pool 1
out = max_pool_2d(out)
print(f"Pool1:    → {out.shape}  |  0 MACs (comparisons only)")

# Layer 2: Conv 5×5, 16 filters
w2 = np.random.randn(5, 5, 6, 16).astype(np.float32) * 0.1
b2 = np.zeros(16)
out, macs = conv2d_manual(out, w2, b2)
out = relu(out)
total_macs += macs
print(f"Conv2:    → {out.shape}  |  {macs:>10,} MACs")

# Pool 2
out = max_pool_2d(out)
print(f"Pool2:    → {out.shape}  |  0 MACs")

# Flatten
flat = out.reshape(-1)
print(f"Flatten:  → ({flat.shape[0]},)  |  0 MACs")

# FC1: 256 → 120
w3 = np.random.randn(flat.shape[0], 120).astype(np.float32) * 0.1
b3 = np.zeros(120)
fc1 = relu(flat @ w3 + b3)
fc1_macs = flat.shape[0] * 120
total_macs += fc1_macs
print(f"FC1:      → (120,)  |  {fc1_macs:>10,} MACs")

# FC2: 120 → 84
w4 = np.random.randn(120, 84).astype(np.float32) * 0.1
b4 = np.zeros(84)
fc2 = relu(fc1 @ w4 + b4)
fc2_macs = 120 * 84
total_macs += fc2_macs
print(f"FC2:      → (84,)  |  {fc2_macs:>10,} MACs")

# FC3: 84 → 10
w5 = np.random.randn(84, 10).astype(np.float32) * 0.1
b5 = np.zeros(10)
fc3 = fc2 @ w5 + b5
fc3_macs = 84 * 10
total_macs += fc3_macs
print(f"FC3:      → (10,)  |  {fc3_macs:>10,} MACs")

# Softmax for classification
exp_scores = np.exp(fc3 - fc3.max())
probs = exp_scores / exp_scores.sum()
predicted_digit = np.argmax(probs)

print(f"\n{'='*50}")
print(f"Total MACs: {total_macs:,}")
print(f"Predicted digit: {predicted_digit}")
print(f"Confidence: {probs[predicted_digit]*100:.1f}%")
print(f"\nAt 1 GMAC/s: {total_macs/1e9*1e6:.1f} µs per inference")
print(f"At 100 GMAC/s: {total_macs/1e11*1e6:.2f} µs per inference")
```

---

## 7. 计算与存储：真正的瓶颈

计算各类层的**算术强度**，即每字节数据对应的运算数：

| 层类型 | 计算 | 加载数据 | 算术强度 |
|:-----------|:--------|:------------|:-------------------|
| 卷积（3×3、C=64、M=64） | O²×9×64×64 MAC | 权重 9×64×64 = 37K 字节 | **O² 次/字节**，高 |
| FC（1024→512） | 1024×512 MAC | 权重 1024×512 = 524K 字节 | **1 次/字节**，低 |

**卷积层**算术强度高，每取一字节可执行大量计算，适合加速。

**全连接层**算术强度低，每个权重对单个输入只用一次，本质上受存储限制。

```mermaid
flowchart TD
    subgraph Design["Accelerator Design Challenge"]
        CONV["Conv Layers<br/>• High compute<br/>• High reuse<br/>• Compute-bound ✅"] 
        FC["FC Layers<br/>• Low compute<br/>• Low reuse<br/>• Memory-bound ❌"]
        CONV -.->|"Design optimizes for"| CONV
        FC -.->|"Bottleneck area"| FC
    end
    
    style CONV fill:#4CAF50,color:#fff
    style FC fill:#E53935,color:#fff
```

> **设计影响**：ResNet、EfficientNet 等现代 CNN 刻意减少 FC、增加卷积，部分原因是卷积固有的数据复用使它更适合硬件。

---

## 核心要点

- CNN 用**卷积、激活和池化**提取特征，随后以 **FC 层**分类
- **ReLU** 只需一个 MUX，成本很低；**最大池化**只需比较器，主要成本在卷积与 FC
- 此 **LeNet-5** 约需 280K MAC、44K 参数，虽小，却涵盖全部关键概念
- 卷积主导**计算**，FC 主导**参数**，这种差异塑造了加速器设计
- **数据复用**是首要优化原则，可减少 5～100 倍存储流量并大幅降低能耗
- **PE 阵列**通过转发与广播模式最大化复用，模块 4 将深入
- **算术强度**决定层受计算还是存储限制

---

## 练习题

### 题目 1：完整 CNN 分析

> **背景**：*SmartCam AI* 在安防摄像头部署图像分类器：
>
> | 层 | 类型 | 详情 |
> |:------|:-----|:--------|
> | 1 | 卷积 | 输入 32×32×3，核 3×3，8 滤波器，步长 1，填充 1 |
> | 2 | 最大池化 | 2×2 |
> | 3 | 卷积 | 核 3×3，16 滤波器，步长 1，填充 0 |
> | 4 | 最大池化 | 2×2 |
> | 5 | FC | → 64 |
> | 6 | FC | → 5 类：人、车、自行车、狗、无目标 |
>
> **任务**：
> - (a) 跟踪每层尺寸，第 5 层 FC 输入大小是多少？[3]
> - (b) 计算全网络总 MAC。[2]
> - (c) 芯片有 16 个 INT8 MAC、运行于 100 MHz，最大 FPS 多少？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 尺寸：

| 层 | 输出 |
|:------|:-------|
| 输入 | 32×32×3 |
| Conv1（3×3、8F、P=1） | ⌊(32+2−3)/1⌋+1 = 32 → 32×32×8 |
| MaxPool 2×2 | 16×16×8 |
| Conv2（3×3、16F、P=0） | ⌊(16−3)/1⌋+1 = 14 → 14×14×16 |
| MaxPool 2×2 | 7×7×16 |
| 展平 | 7×7×16 = **784** |
| FC1 | 64 |
| FC2 | 5 |

FC1 输入：**784 个神经元**。

**(b)** 总 MAC：

| 层 | MAC |
|:------|:-----|
| Conv1 | 32×32×9×3×8 = **221,184** |
| Conv2 | 14×14×9×8×16 = **225,792** |
| FC1 | 784×64 = **50,176** |
| FC2 | 64×5 = **320** |
| **总计** | **497,472** |

**(c)** 最大 FPS：
- 吞吐 16 × 100 MHz = 1.6 GMAC/s
- 每帧 497,472/(1.6×10⁹) = 0.000311 秒 = 0.311 ms
- 最大 **3,215 FPS** ✅，轻松超出实时要求

</details>

### 题目 2：数据复用的影响

> **背景**：*EcoChip* 设计电池供电野生动物摄像头，每次推理预算 50 µJ。卷积层输入 16×16×32，核 3×3，64 滤波器。
>
> **已知**：
> - MAC 能耗 0.1 pJ
> - 片上 SRAM 每字节读 5 pJ
> - 片外 DRAM 每字节读 200 pJ
> - 全部 INT8，每值 1 字节
>
> **任务**：
> - (a) 总 MAC 多少？[1]
> - (b) 无复用、所有数据来自 DRAM，总能耗多少？预算够吗？[2]
> - (c) 权重片上保存，输入从 DRAM 仅读一次，再从本地缓冲复用，新能耗多少？[2]
> - (d) 从 (b) 到 (c) 节省几倍能耗？[1]

<details>
<summary><b>解答</b></summary>

**(a)** MAC：
- 输出 ⌊(16−3)/1⌋+1 = 14 → 14×14×64
- MAC = 14×14×9×32×64 = **3,612,672**

**(b)** 无复用，全由 DRAM 提供：
- 每 MAC 需 2 字节，权重与输入各 1
- DRAM 访问 3,612,672 × 2 = 7,225,344 字节
- 计算 3,612,672 × 0.1 pJ = 361,267 pJ = **0.36 µJ**
- 存储 7,225,344 × 200 pJ = 1,445,068,800 pJ = **1,445 µJ**
- 合计 **1,445.4 µJ**
- 预算 50 µJ，❌ **超过约 29 倍**

**(c)** 智能管理：
- **权重**：3×3×32×64 = 18,432 字节 SRAM；能耗 18,432×5 = 92,160 pJ = 0.092 µJ。各权重跨 196 个输出位置复用，仅读一次。
- **输入**：16×16×32 = 8,192 字节 DRAM；能耗 8,192×200 = 1,638,400 pJ = 1.64 µJ。跨重叠窗口复用。
- 计算不变，为 0.36 µJ
- **合计 0.36+0.092+1.64 = 2.09 µJ** ✅，远小于 50 µJ

**(d)** 节省倍数：
- 1,445.4/2.09 = **691 倍**
- 巨大下降说明数据复用为何是加速器最重要的优化

</details>

### 题目 3：架构对比

> **背景**：在同一芯片评估两种 CNN：
>
> **架构 A（传统）**：
> - Conv1：56×56×64，K=3，64 滤波器 → Conv2：相同 → FC：200,704 → 1000
>
> **架构 B（现代）**：
> - Conv1：56×56×64，K=3，64 滤波器 → Conv2：相同 → 全局平均池化 → FC：64 → 1000
>
> 卷积层相同，区别在于进入分类部分的方式。
>
> **任务**：
> - (a) A 的 FC MAC 数？[1.5]
> - (b) B 的 FC MAC 数？[1.5]
> - (c) 哪种更适合硬件？从算术强度与存储需求解释。[3]

<details>
<summary><b>解答</b></summary>

**(a)** A 的 FC：
- Conv2 输出 56×56×64，Same 填充
- 展平 56×56×64 = 200,704 神经元
- FC：200,704×1,000 = **200,704,000 MAC**
- 参数 **200.7M 权重**，INT8 约 200 MB

**(b)** B 的 FC：
- Conv2 输出 56×56×64
- 全局平均池化把各通道平均为一值，得到 64 神经元
- FC：64×1,000 = **64,000 MAC**
- 参数 **64,000 权重**，INT8 约 64 KB

**(c)** B 更适合硬件：

| 指标 | A | B | 优势 |
|:-------|:-------|:-------|:----------|
| FC MAC | 200.7M | 64K | B **少 3,136 倍** |
| FC 参数 | 200.7M | 64K | B **存储少 3,136 倍** |
| FC 算术强度 | 1 次/字节 | 1 次/字节 | 相同，均受存储限制 |
| FC 总存储 | ~200 MB | ~64 KB | **B 可放片上** |

A 仅 FC 就要 200 MB 权重，远超片上 SRAM，所有权重须从 DRAM 流入，严重受存储限制、能效低。

B 用全局平均池化先压缩空间维度，参数减少 3000 倍以上。64 KB 权重可轻松放入 SRAM，实现充分数据复用。

因此 ResNet、EfficientNet、MobileNet 等现代架构使用全局池化替代大型 FC，这是面向硬件的设计选择。

</details>

---

译注：这里是 28×28 输入的简化 LeNet 变体，并非原版 LeNet-5 的逐项复现。原文“前一章练习题 3”的 86～99% 能耗比例实际来自本模块 MAC 章节；能耗占比与计算单元是否停顿也不是同一概念。算术强度表仅计权重流量，以一次 MAC 为一次运算。题目 2 理想能耗未计重复的本地缓冲访问、输出写入和控制开销；691 倍是该简化模型的结果。

[← 卷积运算](03_convolution_arithmetic.zh-CN.md) | [下一模块：加速器架构 →](../MODULE_4_ACCELERATOR_ARCH/README.zh-CN.md)

[English](04_cnn_architectures.md)
