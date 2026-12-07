# 卷积运算

> **学习目标**
> - 掌握卷积核、步长、填充及其对输出尺寸的影响
> - 推导并应用任意卷积层的输出尺寸公式
> - 精确统计卷积中的 MAC、乘法与加法次数
> - 理解真实 CNN 层的多通道、多滤波器卷积

---

## 1. 什么是卷积？

神经网络中的**卷积**是一种滑动窗口运算，从输入中提取特征。它是卷积神经网络（CNN）的基本运算，后者广泛用于图像分类、目标检测和视频分析。

> **类比**：侦探拿放大镜检查大照片，逐块移动寻找边缘、纹理和形状。放大镜是**卷积核/滤波器**，照片是**输入特征图**，在各位置记录的发现组成**输出特征图**。

```mermaid
flowchart LR
    INPUT["Input<br/>Feature Map<br/>(5×5)"] --> |"Slide kernel<br/>across input"| CONV["Convolution<br/>Operation"]
    KERNEL["Kernel / Filter<br/>(3×3)"] --> CONV
    CONV --> OUTPUT["Output<br/>Feature Map<br/>(3×3)"]
    
    style INPUT fill:#2196F3,color:#fff
    style KERNEL fill:#FF9800,color:#fff
    style OUTPUT fill:#4CAF50,color:#fff
```

### 逐元素操作

每个位置，卷积核与一块输入重叠。我们进行**逐元素乘法**，然后将所有乘积**求和**：

```
Position (0,0):
┌─────────────┐     ┌─────────────┐
│ 1  2  3  .  . │     │ a  b  c │
│ 6  7  8  .  . │  ×  │ d  e  f │  =  1·a + 2·b + 3·c + 
│ 11 12 13 .  . │     │ g  h  i │     6·d + 7·e + 8·f +
│ .  .  .  .  . │                      11·g + 12·h + 13·i
│ .  .  .  .  . │
└─────────────┘
```

该和成为输出中的**一个元素**。随后卷积核滑向下一个位置并重复。

---

## 2. 三个控制参数

### 2.1 卷积核大小（K）

卷积核（也称滤波器）是学习所得的小型权重矩阵。常见大小如下：

| 核大小 | 参数量 | 用途 |
|:------------|:-----------|:---------|
| 1×1 | 1 | 通道混合（逐点卷积） |
| 3×3 | 9 | 最常见，平衡感受野与成本 |
| 5×5 | 25 | 更大感受野，早期架构使用 |
| 7×7 | 49 | 用于深网络首层，如 ResNet |

### 2.2 步长（S）

步长决定每步卷积核**移动多少个位置**：

```mermaid
flowchart LR
    subgraph S1["Stride = 1"]
        A1["Pos 0"] --> A2["Pos 1"] --> A3["Pos 2"] --> A4["Pos 3"]
    end
    
    subgraph S2["Stride = 2"]
        B1["Pos 0"] --> B2["Pos 2"] --> B3["Pos 4"]
    end
    
    style S1 fill:#2196F3,color:#fff
    style S2 fill:#FF9800,color:#fff
```

- **步长 1**：每次移动一个位置，重叠最多，输出最大
- **步长 2**：隔一个位置移动，输出尺寸约减半
- **步长 S**：输出尺寸约缩小 S 倍

### 2.3 填充（P）

填充在卷积前向输入边缘添加**零**：

```
Without padding (P=0):        With padding (P=1):
┌─────────────┐               ┌───────────────────┐
│ 1  2  3  4  5 │               │ 0  0  0  0  0  0  0 │
│ 6  7  8  9 10 │               │ 0  1  2  3  4  5  0 │
│11 12 13 14 15 │               │ 0  6  7  8  9 10  0 │
│16 17 18 19 20 │               │ 0 11 12 13 14 15  0 │
│21 22 23 24 25 │               │ 0 16 17 18 19 20  0 │
└─────────────┘               │ 0 21 22 23 24 25  0 │
   (5×5)                       │ 0  0  0  0  0  0  0 │
                               └───────────────────┘
                                  (7×7 after padding)
```

**为何填充？**
- 无填充时，经过多层后输出尺寸快速缩小
- “Same”填充（P = K//2）保留空间尺寸
- 确保边缘像素获得与内部像素相当的处理

---

## 3. 输出尺寸公式

输入 **N×N**、核 **K×K**、步长 **S**、填充 **P** 时：

```
Output dimension = ⌊(N + 2P - K) / S⌋ + 1
```

这是 CNN 硬件规模设计最重要的公式之一。下面验证：

### 例 1：无填充，步长 1
- 输入 5×5，核 3×3，步长 1，填充 0
- 输出 ⌊(5+0−3)/1⌋+1 = 2+1 = **3×3** ✓

### 例 2：Same 填充，步长 1
- 输入 5×5，核 3×3，步长 1，填充 1
- 输出 ⌊(5+2−3)/1⌋+1 = 4+1 = **5×5** ✓，与输入相同

### 例 3：步长 2
- 输入 28×28，核 5×5，步长 2，填充 0
- 输出 ⌊(28+0−5)/2⌋+1 = ⌊11.5⌋+1 = **12×12**

### 例 4：LeNet-5 首层
- 输入 28×28，核 5×5，步长 1，填充 0
- 输出 ⌊(28+0−5)/1⌋+1 = 23+1 = **24×24** ✓

```mermaid
flowchart TD
    A["Input: N×N"] --> B{"Apply Formula"}
    P_val["Padding: P"] --> B
    K_val["Kernel: K×K"] --> B
    S_val["Stride: S"] --> B
    B --> C["Output: O×O<br/>O = ⌊(N+2P-K)/S⌋ + 1"]
    
    style C fill:#4CAF50,color:#fff
```

---

## 4. 统计运算量

### 4.1 单通道、单滤波器

每个输出像素，卷积核执行：
- **K² 次乘法**，逐元素相乘
- **K²−1 次加法**，累加全部乘积

完整输出有 O² 个像素，因此：

```
Total MACs per convolution = O² × K²
Total multiplications = O² × K²
Total additions = O² × (K² - 1)
```

**例子**：输入 5×5，核 3×3，步长 1，无填充，输出 3×3：

```
MACs = 3² × 3² = 9 × 9 = 81
```

### 4.2 多通道卷积

真实图像有多个通道，如 RGB 的 3 通道，因此核必须是相匹配的三维结构：

```mermaid
flowchart LR
    subgraph Input["Input (H×W×C)"]
        R["Channel 1<br/>(R)"]
        G["Channel 2<br/>(G)"]
        B["Channel 3<br/>(B)"]
    end
    
    subgraph Kernel["3D Kernel (K×K×C)"]
        KR["K×K"]
        KG["K×K"]
        KB["K×K"]
    end
    
    Input --> |"element-wise<br/>multiply + sum<br/>across channels"| OUT["One Output<br/>Pixel"]
    Kernel --> OUT
    
    style Input fill:#2196F3,color:#fff
    style Kernel fill:#FF9800,color:#fff
    style OUT fill:#4CAF50,color:#fff
```

对于 **C 个输入通道**：

```
MACs per output pixel = K² × C
Total MACs = O² × K² × C
```

### 4.3 多滤波器卷积（完整层）

卷积层使用 **M 个不同滤波器**，产生 M 个输出通道：

```
Total MACs = O² × K² × C × M
```

其中：
- O：输出空间尺寸
- K：卷积核大小
- C：输入通道数
- M：输出通道数，即滤波器数

### 完整的七重循环表示

完整卷积可以用 7 层嵌套循环表示：

```python
for n in range(batch_size):      # N: batch dimension
  for m in range(num_filters):    # M: output channels
    for p in range(out_height):   # P: output rows
      for q in range(out_width):  # Q: output columns
        for c in range(in_channels):  # C: input channels
          for r in range(K):      # R: kernel rows
            for s in range(K):    # S: kernel columns
              output[n][m][p][q] += weight[m][c][r][s] * input[n][c][p*S+r][q*S+s]
```

> **硬件关键认识**：这 7 层循环给予设计者巨大灵活性。可选择**并行哪些循环**，如空间、通道或滤波器，并依据硬件资源选择**顺序执行哪些循环**。这正是模块 4 **数据流设计**的基础。

---

## 5. 例题：逐层统计运算量

分析一个简单 CNN 的前两层：

**第 1 层**：输入 32×32×3，5×5 核，16 滤波器，步长 1，无填充。

```
Output size = ⌊(32 - 5)/1⌋ + 1 = 28×28×16
MACs = 28 × 28 × 5 × 5 × 3 × 16 = 28² × 25 × 3 × 16
     = 784 × 25 × 48 = 940,800 MACs
```

**第 2 层**：2×2 池化后输入 14×14×16，3×3 核，32 滤波器，步长 1，无填充。

```
Output size = ⌊(14 - 3)/1⌋ + 1 = 12×12×32
MACs = 12 × 12 × 3 × 3 × 16 × 32 = 144 × 9 × 512
     = 663,552 MACs
```

**两层总计**：940,800 + 663,552 = **1,604,352 MAC**。

```mermaid
flowchart LR
    A["Input<br/>32×32×3"] -->|"Conv 5×5×16<br/>940K MACs"| B["28×28×16"]
    B -->|"MaxPool 2×2"| C["14×14×16"]
    C -->|"Conv 3×3×32<br/>664K MACs"| D["12×12×32"]
    
    style A fill:#2196F3,color:#fff
    style D fill:#4CAF50,color:#fff
```

---

## 6. 代码示例：卷积计算器

```python
def conv_layer_analysis(name, input_h, input_w, input_c, 
                        kernel_size, num_filters, stride=1, padding=0):
    """
    Analyze a convolution layer: output dimensions, MACs, 
    parameters, and memory requirements.
    """
    # Output dimensions
    out_h = (input_h + 2 * padding - kernel_size) // stride + 1
    out_w = (input_w + 2 * padding - kernel_size) // stride + 1
    out_c = num_filters
    
    # Operation counts
    macs_per_output = kernel_size * kernel_size * input_c
    total_output_pixels = out_h * out_w * out_c
    total_macs = total_output_pixels * macs_per_output // out_c * out_c
    # Correction: MACs = out_h × out_w × K² × C_in × num_filters
    total_macs = out_h * out_w * kernel_size**2 * input_c * num_filters
    total_multiplications = total_macs
    total_additions = out_h * out_w * (kernel_size**2 * input_c - 1) * num_filters
    
    # Parameters (weights + biases)
    num_weights = kernel_size * kernel_size * input_c * num_filters
    num_biases = num_filters
    total_params = num_weights + num_biases
    
    # Memory (assuming INT8 = 1 byte per value)
    input_memory = input_h * input_w * input_c  # bytes
    output_memory = out_h * out_w * out_c  # bytes
    weight_memory = num_weights  # bytes
    
    print(f"\n{'=' * 50}")
    print(f"Layer: {name}")
    print(f"{'=' * 50}")
    print(f"  Input:  {input_h}×{input_w}×{input_c}")
    print(f"  Kernel: {kernel_size}×{kernel_size}, Filters: {num_filters}, "
          f"Stride: {stride}, Padding: {padding}")
    print(f"  Output: {out_h}×{out_w}×{out_c}")
    print(f"{'─' * 50}")
    print(f"  Total MACs:         {total_macs:>12,}")
    print(f"  Multiplications:    {total_multiplications:>12,}")
    print(f"  Additions:          {total_additions:>12,}")
    print(f"  Parameters:         {total_params:>12,}")
    print(f"{'─' * 50}")
    print(f"  Input memory:       {input_memory:>12,} bytes")
    print(f"  Weight memory:      {weight_memory:>12,} bytes")
    print(f"  Output memory:      {output_memory:>12,} bytes")
    
    return {
        'out_h': out_h, 'out_w': out_w, 'out_c': out_c,
        'macs': total_macs, 'params': total_params,
        'input_mem': input_memory, 'weight_mem': weight_memory,
        'output_mem': output_memory
    }

# Analyze a simple CNN pipeline
print("╔══════════════════════════════════════════════════╗")
print("║       CNN Layer-by-Layer Analysis                ║")
print("╚══════════════════════════════════════════════════╝")

# Layer 1: First convolution
l1 = conv_layer_analysis("Conv1", 32, 32, 3, 
                         kernel_size=5, num_filters=16, stride=1, padding=0)

# After 2×2 max pooling (halves spatial dimensions)
l2 = conv_layer_analysis("Conv2", l1['out_h']//2, l1['out_w']//2, l1['out_c'],
                         kernel_size=3, num_filters=32, stride=1, padding=0)

# Summary
total_macs = l1['macs'] + l2['macs']
total_params = l1['params'] + l2['params']
print(f"\n{'═' * 50}")
print(f"TOTAL across all layers:")
print(f"  MACs:       {total_macs:>12,}")
print(f"  Parameters: {total_params:>12,}")
print(f"  At 1 GMAC/s: {total_macs / 1e9 * 1000:.2f} ms per inference")
```

---

## 核心要点

- **卷积**：小卷积核滑过输入，在各位置逐元素相乘并求和
- 三个参数：**核大小**决定感受野，**步长**决定移动距离，**填充**处理边缘
- **输出尺寸公式** `⌊(N + 2P - K) / S⌋ + 1` 是硬件规模估计的基础
- 卷积层 MAC 总数：**O_h × O_w × K² × C_in × C_out**
- 多通道卷积主导 CNN 的计算开销
- 卷积的**七重嵌套循环**让硬件设计者自由选择并行与数据排序策略

---

## 练习题

### 题目 1：尺寸侦探

> **背景**：*PixelAI Corp* 的图像分类流水线输入为标准 ImageNet 尺寸 224×224×3。首层使用 64 个 7×7 滤波器，步长 2、填充 3。
>
> **任务**：
> - (a) 计算输出尺寸。[1.5]
> - (b) 这一层需要多少 MAC？[2]
> - (c) 共多少参数（权重与偏置）？[1]
> - (d) 芯片为 100 GMAC/s 时，该层耗时多少？[1.5]

<details>
<summary><b>解答</b></summary>

**(a)** 输出尺寸：
- O = ⌊(224+2×3−7)/2⌋+1 = ⌊223/2⌋+1 = 111+1 = **112**
- 输出 **112×112×64**

**(b)** MAC：
- 112 × 112 × 7 × 7 × 3 × 64
- = 12,544 × 49 × 192
- = 12,544 × 9,408
- = **117,973,632，约 1.18 亿 MAC**

**(c)** 参数：
- 权重 7 × 7 × 3 × 64 = **9,408**
- 偏置 64
- 共 **9,472**

**(d)** 延迟：
- 117,973,632/100,000,000,000 = **0.00118 秒 ≈ 1.18 ms**

</details>

### 题目 2：多层分析

> **背景**：*DroneVision* 使用三层 CNN 检测障碍物：
> - 第 1 层：输入 64×64×3，3×3 核，16 滤波器，步长 1、填充 1
> - MaxPool：2×2，尺寸减半
> - 第 2 层：3×3 核，32 滤波器，步长 1、填充 1
> - MaxPool：2×2
> - 第 3 层：3×3 核，64 滤波器，步长 1、填充 0
>
> **任务**：
> - (a) 计算各卷积层与池化后的输出尺寸。[3]
> - (b) 哪层 MAC 最多？哪层参数最多？[2]
> - (c) 加速器有 256 个 INT8 MAC，运行于 200 MHz，能达到 30 FPS 吗？展示计算。[2]

<details>
<summary><b>解答</b></summary>

**(a)** 尺寸跟踪：

| 阶段 | 输出尺寸 |
|:------|:-----------------|
| 输入 | 64×64×3 |
| Conv1（3×3、16F、P=1） | ⌊(64+2−3)/1⌋+1 = 64 → **64×64×16** |
| MaxPool 2×2 | **32×32×16** |
| Conv2（3×3、32F、P=1） | ⌊(32+2−3)/1⌋+1 = 32 → **32×32×32** |
| MaxPool 2×2 | **16×16×32** |
| Conv3（3×3、64F、P=0） | ⌊(16−3)/1⌋+1 = 14 → **14×14×64** |

**(b)** 运算和参数：

| 层 | MAC | 参数 |
|:------|:-----|:-----------|
| Conv1 | 64×64×9×3×16 = **1,769,472** | 3×3×3×16+16 = **448** |
| Conv2 | 32×32×9×16×32 = **4,718,592** | 3×3×16×32+32 = **4,640** |
| Conv3 | 14×14×9×32×64 = **3,612,672** | 3×3×32×64+64 = **18,496** |

- **MAC 最多**：第 2 层，4.72M
- **参数最多**：第 3 层，18,496

**(c)** 帧率：
- 每帧 1.77M + 4.72M + 3.61M = **10.1M MAC**
- 吞吐 256 × 200 MHz = **51.2 GMAC/s**
- 每帧 10.1M/51.2G = **0.197 ms**
- 最大帧率约 **5,076 FPS**
- ✅ **远超 30 FPS**，约 169 倍。对小模型而言硬件过度配置；实践中更大模型或功耗约束会成为限制。

</details>

### 题目 3：存储带宽瓶颈

> **背景**：卷积层输入 56×56×128，核 3×3，256 滤波器，步长 1、填充 1。全部 INT8，每值 1 字节。加速器有 4,096 个 1 GHz MAC，片外带宽 50 GB/s。
>
> **任务**：
> - (a) 总 MAC 数？[1]
> - (b) 纯计算耗时？[1]
> - (c) 输出留片上，输入和权重需加载多少字节？[2]
> - (d) 传输耗时多少？受计算还是存储限制？[2]

<details>
<summary><b>解答</b></summary>

**(a)** 总 MAC：
- 输出 ⌊(56+2−3)/1⌋+1 = 56，即 56×56×256
- MAC = 56 × 56 × 3 × 3 × 128 × 256 = 3,136 × 9 × 32,768
- = **924,844,032，约 9.25 亿**

**(b)** 计算时间：
- 吞吐 4,096 × 1 GHz = 4.096 TMAC/s
- 925M/4,096G = **0.226 ms**

**(c)** 存储字节：
- 输入 56 × 56 × 128 = **401,408 字节（392 KB）**
- 权重 3 × 3 × 128 × 256 = **294,912 字节（288 KB）**
- 共 **696,320 字节，约 680 KB**

**(d)** 传输时间：
- 696,320/(50×10⁹) = **0.0139 ms**
- 计算 0.226 ms 远大于存储 0.014 ms
- **受计算限制**，瓶颈在乘法器而非存储，是好消息
- 但假设完美数据复用。若每个滤波器都重取输入，原文估计存储时间增 256 倍至 3.56 ms，变为严重受存储限制

</details>

---

译注：公式假设普通非空洞卷积；Same 填充保持尺寸还要求步长 1 等条件。七重循环原码的 `S` 既被用于步长符号又易与循环索引混淆，按原样保留。题目 3 若只重复输入读取，权重流量不同比例放大，不能把总传输时间统一乘 256。性能均为理想计算估计，未计接口与调度开销。

[← MAC 运算](02_mac_operations.zh-CN.md) | [下一章：CNN 架构与数据复用 →](04_cnn_architectures.zh-CN.md)

[English](03_convolution_arithmetic.md)
