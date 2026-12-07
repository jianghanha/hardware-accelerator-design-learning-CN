# Eyeriss 案例：高能效推理加速器

> **学习目标**
> - 理解 TPU 等标准二维脉动阵列处理可变卷积尺寸时的困难
> - 区分 MIT 专用 Eyeriss 架构与大型数据中心架构
> - 理解行驻留（RS）如何映射到分层 PE 网格
> - 学习用游程编码处理硬件中的零值

---

## 1. Eyeriss 简介

**2016 年 MIT** 在国际固态电路会议（ISSCC）展示突破性的空间加速器 **Eyeriss**。Google TPU 等设计以大量 MAC 处理数据中心规模推理，Eyeriss 则面向另一端：**边缘计算**。

Eyeriss 专为智能手机、物联网设备和电池摄像头的视觉处理设计，证明数据搬运方式（数据流）比简单堆积乘法器更影响能耗。

---

## 2. 大型权重驻留阵列的问题

TPU v1 的 256×256 权重驻留阵列非常擅长**全连接层**与大型矩阵乘法。

但 ResNet、MobileNet 等视觉模型常用：
- **3×3 滤波器**
- **1×1 逐点卷积**

若把小型 3×3 卷积直接载入 256×256 网格，**硬件利用率极低**。在 65,536 个位置只固定 9 个权重，该块 99.9% MAC 空闲。大阵列不易灵活处理参数少但激活图很大的层。

---

## 3. 一维处理单元（PE）

Eyeriss 把卷积分解为一维基本构件，提出**行驻留（RS）**数据流：
1. 一维权重行完全固定于单个 PE 本地寄存器。
2. 一维输入像素行滑动流过 PE。
3. PE 线性累加一维卷积的部分和。

### 3.1 从一维到二维的分层映射

Eyeriss 使用 **12×14** 专用 PE 网格，共 168 MAC，映射可自然扩展：
1. **一维卷积（单 PE 内）**：一个 PE 处理 1×3 滤波器行与 1×Width 输入行的卷积。
2. **二维卷积（跨一列）**：垂直堆叠 3 PE，处理 3×3 核的三行，部分和向下组合为完整二维卷积。
3. **多通道（跨行）**：RGB 等不同输入通道沿水平方向分布到不同列，结果在网格底部折叠归约。

数据流依靠灵活逻辑折叠，而非刚性 N×N 矩阵点积布局，因此可把 3×3、1×1 或 AlexNet 的 11×11 滤波器映射到硬件，尽量减少空闲 PE。

---

## 4. Eyeriss 存储层次

RS 最大化复用，也需要比标准设计复杂得多的存储架构。Eyeriss 采用**三级分层存储**：

```mermaid
graph TD
    DRAM((Off-chip DRAM)) -->|1000 pJ| GLB[Global Buffer<br/>108 KB SRAM]
    GLB -->|50 pJ| NoC{{Flexible NoC Router}}
    NoC -->|20 pJ| SPad[PE Scratchpad<br/>Registers]
    SPad -->|1 pJ| ALU[ALU MAC Unit]
    
    style GLB fill:#2196F3,color:#fff
    style NoC fill:#9C27B0,color:#fff
    style SPad fill:#FF9800,color:#fff
    style ALU fill:#4CAF50,color:#fff
```

这一结构对应第 2 章能耗表。把滑动窗口操作数保存在最低层暂存器（SPad），可减少全局连线往返、大幅降低每次推理能耗。

### 5. 多级数据复用

原文称 Eyeriss 首次把复用分为两类：
1. **空间复用（PE 内）**：寄存器到 ALU 搬运，能耗 1×。
2. **时间复用（PE 网格间）**：权重同时多播至一行 PE，避免各自从 DRAM 读取。

均衡两者使**总复用因子**比标准设计高 10 倍，即同一 CNN 的 DRAM 访问少 10 倍。

---

## 5. 硬件原生利用稀疏性

Eyeriss 还有一项重要能效创新：处理零值。ReLU 后通常有 40%～60% 特征图值为 **0.0**。

乘零结果仍为零。取零、传零、驱动 MAC 计算 W×0 都浪费能量。

Eyeriss 在硬件中使用**游程编码（RLE）**：
- 全局缓冲读出数据时，编码器扫描零。
- `[4,0,0,0,7]` 压缩为类似 `(值4,跳过0)`、`(值7,跳过3)`。
- NoC 仅在总线上传非零数据包。
- PE 收到跳过信号时，对 MAC 乘法器执行**时钟门控**，关闭无用活动。

这种压缩可减少 30%～50% 带宽，在出现稀疏时停用高功耗逻辑！

### 代码示例：模拟 RLE 跳零

```python
def simulate_eyeriss_rle(data_stream):
    """Simulate hardware-level zero-skipping via RLE."""
    compressed_packets = []
    skip_count = 0
    energy_with_rle = 0
    
    for val in data_stream:
        if val == 0:
            skip_count += 1
        else:
            # Packet contains value and number of zeros skipped before it
            compressed_packets.append({"val": val, "skip": skip_count})
            skip_count = 0
            energy_with_rle += 1  # 1 unit for processing non-zero
            
    return compressed_packets, energy_with_rle

# Imagine a post-ReLU activation stream
stream = [12, 0, 0, 0, 8, 0, 0, 4, 0]
packets, energy = simulate_eyeriss_rle(stream)

print(f"Original Stream:   {stream}")
print(f"Compressed (RLE): {packets}")
print(f"Energy (Naive):   {len(stream)}")
print(f"Energy (Eyeriss): {energy} (Clock-gated the zeros!)")
```

---

## 6. 例题：映射 3×3 滤波器

观察 RS 如何将一个 3×3 滤波器映射到网格。

**滤波器 W：**
- 第一行 R₁：`[w1,w2,w3]`
- 第二行 R₂：`[w4,w5,w6]`
- 第三行 R₃：`[w7,w8,w9]`

**硬件映射：**
- **PE(x,1)** 装载 R₁ 并驻留。
- **PE(x,2)** 装载 R₂ 并驻留。
- **PE(x,3)** 装载 R₃ 并驻留。

**数据流：**
1. **输入流**：像素行 $I_{row}$ 多播到该列。
2. **PE(x,1)**：计算 $I_{row}*R_1$ 的一维卷积，结果下传。
3. **同步**：下一周期输入行到达 PE(x,2) 时，与 PE(x,1) 部分和结合。
4. **效率**：权重驻留使全局存储只需读取 9 权重一次；输入行多播使三个 PE 共用一次缓冲读取。

---

## 核心要点

- Eyeriss 体现边缘加速器优先节能、而非原始吞吐量的设计。
- 大型方形二维阵列不够灵活，处理小型 3×3 或 1×1 卷积时可能利用不足。
- **行驻留**把卷积分成一维行，映射到单 PE，再跨列组合。
- **三级存储层次**（全局缓冲 → NoC → PE 暂存器）让滑动窗口保持局部。
- 硬件原生 **RLE** 压缩零值，大幅减少总线流量，并对 MAC 逻辑时钟门控。

---

## 练习题

### 题目 1：空闲网格利用率

> **背景**：有 256×256 TPU 式稠密网格和灵活的 16×16 Eyeriss 式网格，执行单输入通道、单输出特征图的 5×5 空间卷积。
>
> **任务**：
> - (a) 对题设严格限制的 TPU 映射，权重只锁在 N×M 角落，有多少 MAC 活跃？利用率多少？[2]
> - (b) 为什么 Eyeriss RS 不受同样限制？[1]

<details>
<summary><b>解答</b></summary>

**(a)** TPU 利用率：
- 5×5 核有 25 权重，固定在 5×5 MAC 网格。
- 活跃 25，总计 65,536。
- 利用率 25/65,536 = **0.038%**。

**(b)** Eyeriss 灵活性：
- RS 将核分为 5 行 1×5，分配至一列 5 PE。NoC 可在其他行列动态复制工作，并行处理不同滑动输入片段，让其余 PE 保持忙碌。

</details>

### 题目 2：RLE 节能

> **背景**：某 Eyeriss 类芯片处理的层有 60% 激活为零。
> - 标准 MAC 为 **10 pJ**。
> - 检测到跳过时，PE 时钟门控令该周期能耗降为 **0.5 pJ**。
>
> **任务**：计算每 MAC 周期平均能耗。[2]

<details>
<summary><b>解答</b></summary>

- 40% 周期活跃：0.4 × 10 = 4 pJ。
- 60% 周期门控：0.6 × 0.5 = 0.3 pJ。
- 平均 **4.3 pJ**。
- **结果**：无需权重剪枝，仅硬件跳零就减少 **57%** 计算能耗。

</details>

---

译注：原文“空间复用/时间复用”标签与常用定义相反：同 PE 跨时刻复用通常称时间复用，不同 PE 共享称空间复用。真实卷积映射还涉及输入/输出通道和空间并行，TPU 处理 3×3 核不必只激活 9 MAC，题目利用率仅适用于所限定的朴素映射。原文第 1 题缺少折叠闭合标签，已补齐；编号重复按原文保留。RLE 示例未编码末尾零个数，完整解码还需要原始长度。

[← 上一章：Roofline](03_memory_roofline_model.zh-CN.md) | [下一模块：优化技术 →](../MODULE_5_OPTIMIZATION/README.zh-CN.md)

[English](04_eyeriss_case_study.md)
