# 数据复用与循环分块

> **学习目标**
> - 把深度神经网络理解为多层嵌套 for 循环
> - 理解循环重排如何改变存储访问模式
> - 定义循环分块及其对片上 SRAM 的重要性
> - 根据本地容量计算最优块尺寸

---

## 1. 卷积是嵌套循环

在 PyTorch 的 `nn.Conv2d` 抽象之下，普通卷积层就是七维嵌套 `for`。

朴素 CPU 实现如下：

```python
# Naive 7D Convolution Loop
for n in range(Batch_Size):
    for co in range(Channels_Out):
        for ci in range(Channels_In):
            for ho in range(Height_Out):
                for wo in range(Width_Out):
                    for kh in range(Kernel_Height):
                        for kw in range(Kernel_Width):
                            # The single MAC operation
                            Output[n, co, ho, wo] += Weight[co, ci, kh, kw] * Input[n, ci, ho*S+kh, wo*S+kw]
```

### 朴素方法的问题

CPU 顺序处理数组。数组大于小型 L1 缓存时，可能不断从慢速 DRAM 取值，用一次便逐出缓存，为下一值腾空间。

神经网络大量复用数据：同一权重用于全部输出空间位置 `ho,wo`，同一输入用于许多输出滤波器 `co`。未优化的循环顺序因此会导致严重的**缓存抖动**。

---

## 2. 循环重排

**循环重排/置换**只交换 `for` 嵌套顺序，不改变数学结果，但改变访问模式。

将 `co` 输出通道循环移至最内层时：
- 取一个输入空间像素和对应权重位置。
- 将输入固定在寄存器中。
- 遍历全部输出通道权重，与该输入相乘。

循环重排是硬件**数据流**的软件对应物。编译器通过改变循环顺序，决定输入、权重、输出哪类数组最频繁地在内层访问，从而隐式决定什么保留在寄存器。

---

## 3. 循环分块（Blocking）

矩阵巨大时，单纯重排不够。如果输入通道有 2048，遍历可能超出 SRAM 容量。

**循环分块**把大矩阵乘法拆成小子矩阵块，使它们适合超快速本地存储，如 TPU 的 24MB SRAM 或 PE 内暂存器。

```mermaid
flowchart TD
    subgraph DRAM ["DRAM (Massive Data)"]
        D1["[Matrix A]"]
        D2["[Matrix B]"]
    end
    
    DRAM -->|Fetch Tile| SRAM
    
    subgraph SRAM ["Local SRAM (Working Tiles)"]
        T1["Tile A (64x64)"]
        T2["Tile B (64x64)"]
    end
    
    SRAM -->|Iterate| MAC["Systolic Array Core"]
    
    style SRAM fill:#4CAF50,color:#fff
    style DRAM fill:#ECEFF1
```

### 分块的数学形式

不一次执行完整 1000×1000 矩阵乘法，而拆成从 DRAM 取块的“外循环”和仅在 SRAM 内计算的“内循环”。

```python
# Tiled Matrix Multiplication
TILE_SIZE = 64

# Outer loops: Fetching tiles from DRAM to SRAM
for i_outer in range(0, M, TILE_SIZE):
    for j_outer in range(0, N, TILE_SIZE):
        for k_outer in range(0, K, TILE_SIZE):
            
            # Inner loops: Processing the tile purely in SRAM
            for i_inner in range(i_outer, i_outer + TILE_SIZE):
                for j_inner in range(j_outer, j_outer + TILE_SIZE):
                    for k_inner in range(k_outer, k_outer + TILE_SIZE):
                        C[i_inner, j_inner] += A[i_inner, k_inner] * B[k_inner, j_inner]
```

确保 A、B、C 的 64×64 子矩阵同时适配 SRAM，可让 MAC 以很高利用率工作。内层完成后，把完整输出块写回 DRAM，再加载下一块。

### 复用的算术

分块目标是最大化**复用因子**。
两个 N×N 矩阵朴素相乘：
- 总运算：$2N^3$
- 无分块读取：$2N^3$，每次点积重新取元素
- **复用因子 1**，每次读取只用一次

块大小为 B 时：
- 权重留在 SRAM 中，供 B 个不同激活使用。
- **复用因子约 B**。
B=64 时，DRAM 流量可减少 **64 倍**，使芯片从数据“饥饿”的受存储限制状态转向计算饱和。

---

## 4. 硬件优化层次

真实加速器使用多级分块和重排。TVM、XLA 等编译器分析芯片物理尺寸并生成循环。

1. **外层分块（DRAM → 全局缓冲）**：适配数 MB 共享片上 SRAM。
2. **内层分块（全局缓冲 → 阵列）**：匹配阵列物理维度，如 256×256。
3. **PE 级重排**：依据哪种方式最省互连功耗，建立权重驻留或输出驻留数据流。

这些优化解释了为什么未经优化的 Python 脚本可能仅有 2% 利用率，而编译后调用 Tensor Core 的脚本可达 95%。

这些优化解释了为什么未经优化的 Python 脚本可能仅有 2% 利用率，而编译后调用 Tensor Core 的脚本可达 95%。

---

## 5. 例题：分块的带宽节省

大矩阵乘法 N=1024，块 B=64。

**情境 A：无分块**
- 对 A 每一行，从 DRAM 读取 B 的每列。
- 总读取字节：$N^2+N^3=1024^2+1024^3\approx\mathbf{1\ GB}$。

**情境 B：64×64 分块**
- 取 A、B 各一个 64×64 块。
- 在 SRAM 内执行 $2\times64^3$ 次运算。
- 总读取字节：$(N/B)^3\times(B^2+B^2)$。
- 原文继续写为 $(N^3/B^2)\times2=(1024^3/64^2)\times2=\mathbf{524\ KB}$。

**原文结论**：用小型 64×64 SRAM 缓存，所需 DRAM 带宽减少近 **2000 倍**，因此分块是深度学习最重要的软件优化。

---

## 核心要点

- 深度学习算法可表示为多维嵌套循环，卷积常用七重循环。
- **循环重排**改变访问顺序，是硬件数据流的软件对应物。
- **循环分块**将大张量拆为适配有限 SRAM 的小块。
- 分块使**复用因子**约随块尺寸增加，大幅减少昂贵 DRAM 流量。
- 理解分块有助于应用模块 4 的 **Roofline**，判断块尺寸使芯片达到峰值还是碰到存储墙。

---

## 练习题

### 题目 1：最优块大小

> **背景**：为加速器设计编译调度，SRAM 恰有 16 KB（16,384 字节）工作区。A×B 得 C，所有值 INT8（1 字节）。
>
> **任务**：A、B、累加 C 同时各装一个 T×T 方块，理论最大 T 是多少？[2]

<details>
<summary><b>解答</b></summary>

- 同时存 3 块。
- $3T^2\le16384$。
- $T^2\le5461.33$。
- $T\le\sqrt{5461.33}\approx73.9$。
- 为便于二进制移位与寻址，常取 2 的幂，选择 **T=64**。
- 用量 $3\times64^2=12,288$ 字节，可放入。

</details>

### 题目 2：尾块问题（填充）

> **背景**：块 64×64，模型输入层尺寸 100×100。
>
> **任务**：
> - (a) 覆盖整个矩阵需几块？[1]
> - (b) 边缘不完整尾块的“表面效率”（活跃 MAC 比例）是多少？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 块数：
- 水平、垂直均需 ceil(100/64)=2。
- 共 **4 块**。

**(b)** 表面效率：
- 第一块 64×64，100% 满。
- 水平尾部只覆盖 100−64=36 个位置，占 36/64 = **56.25%**。
- 右下角占 $(36×36)/(64×64)=\mathbf{31.6\%}$。
- **结果**：尺寸不能整除原生块时会有“内部碎片”，许多 MAC 被迫乘零以保持网格对齐。

</details>

---

译注：第 5 节有明确代数错误：$(N/B)^3(2B^2)=2N^3/B$，不是 $2N^3/B^2$。N=1024、B=64 时为 33,554,432 字节（32 MiB），因此“524 KB/近 2000 倍”不能由该模型推出。这里还假设每元素 1 字节并忽略 C 流量。例题 1 的理论最大整数 T 是 73，64 是附加 2 的幂约束下的选择；实际累加 C 通常比 INT8 更宽。分块代码未处理非整除边界，1000 等尺寸需截断循环上界。原文重复段落保留，缺少的折叠闭合已补齐。

[← 上一章：剪枝与稀疏性](02_pruning_and_sparsity.zh-CN.md) | [下一章：软硬件协同设计 →](04_hw_sw_codesign.zh-CN.md)

[English](03_loop_tiling_reuse.md)
