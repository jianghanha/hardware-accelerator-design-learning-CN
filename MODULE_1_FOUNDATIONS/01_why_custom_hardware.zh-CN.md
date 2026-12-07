# 为什么 AI 需要专用硬件？

> **学习目标**
> - 理解通用处理器（CPU/GPU）为何难以满足 AI 工作负载
> - 比较 AI 可用的计算平台：CPU、GPU、FPGA 和 ASIC
> - 认识推动加速器设计的计算与通信瓶颈
> - 学习关键性能指标：TOPS、FPS 和 GOPS/Watt

---

## 1. AI 硬件问题

从图像分类到语言模型，人工智能工作负载有一个共同点：需要快速、高效地执行**海量数学运算**，主要是乘法和加法。

以简单的图像分类任务为例。模型收到一张照片，需要判断其中是汽车、狗还是建筑。底层处理中，图像会经过多层数学变换，每层涉及数千到数百万次乘加运算。

关键问题是：**这些运算应该由什么硬件执行？**

```mermaid
flowchart LR
    A["📷 Input Image"] --> B["Mathematical<br/>Transformations"]
    B --> C["Feature<br/>Extraction"]
    C --> D["Classification<br/>Result"]
    
    style A fill:#4CAF50,color:#fff
    style D fill:#2196F3,color:#fff
```

答案并不像表面上那么显而易见。下面探讨原因。

---

## 2. 计算平台谱系

运行 AI 工作负载主要有四类平台，各有不同权衡：

```mermaid
graph LR
    subgraph Flexibility["High Flexibility"]
        CPU["🖥️ CPU"]
    end
    subgraph Balance["Balanced"]
        GPU["🎮 GPU"]
    end
    subgraph Configurable["Configurable"]
        FPGA["⚡ FPGA"]
    end
    subgraph Specialized["Maximum Efficiency"]
        ASIC["🔧 ASIC / NPU"]
    end
    
    CPU --> GPU --> FPGA --> ASIC
    
    style CPU fill:#FF9800,color:#fff
    style GPU fill:#4CAF50,color:#fff
    style FPGA fill:#2196F3,color:#fff
    style ASIC fill:#9C27B0,color:#fff
```

### CPU（中央处理器）
CPU 拥有少量**强大而通用的核心**，通常为 4～16 个。每个核心都能处理复杂逻辑、分支和多种指令。但 CPU 的并行性有限：它擅长顺序任务，当数千次相同运算需要同时执行时，就会力不从心。

### GPU（图形处理器）
GPU 采用与 CPU 相反的设计理念。它不是配置少数强大核心，而是集成**数千个更简单的核心**。单个 GPU 核心的能力弱于 CPU 核心，但当任务可拆分为数千个并行子任务时，例如像素级图像处理，GPU 就能提供巨大吞吐量。

> **关键认识**：GPU **只有**在存在并行空间时才能加速。在 GPU 上运行串行程序实际上可能比 CPU *更慢*，因为每个 GPU 核心自身更弱。

### FPGA（现场可编程门阵列）
FPGA 是含有可重配置逻辑块的芯片。你可以**对硬件本身编程**，实现恰好符合需求的电路。这样既能获得接近 ASIC 的性能，又能重新编程以适配不同负载。FPGA 在 AI 任务的能效方面表现突出。

### ASIC（专用集成电路）
ASIC 是为**某一特定任务**设计的芯片。如果为图像分类构建 ASIC，它就只执行这项任务，但效率最高。Google TPU（张量处理单元）和 Apple Neural Engine 都是面向 AI 的 ASIC 实例。

### 对比速览

| 平台 | 核心 | 单核能力 | 并行性 | 灵活性 | 能效 |
|:---|:---|:---|:---|:---|:---|
| **CPU** | 4～16（强大） | 高 | 低 | 很高 | 低 |
| **GPU** | 数千（简单） | 低 | 很高 | 中 | 中 |
| **FPGA** | 可配置 | 中 | 高 | 高 | 高 |
| **ASIC/NPU** | 固定（优化） | 经过优化 | 很高 | 很低 | 很高 |

---

## 3. 计算与通信瓶颈

推动所有加速器设计的基本认识是：

> **每个计算系统都必须完成两件事：计算与通信。**

考虑具有 `M` 个输入的单个人工神经元。它必须：
1. 将每个输入 `x_i` 与权重 `w_i` **相乘** → `M` 次乘法
2. 将所有乘积**相加** → `M-1` 次加法
3. **应用**激活函数 → 1 次运算

如果 `M = 200`，为了低延迟，需要 200 次乘法**并行**发生。拥有 10 个乘法器的 CPU 需要 20 轮串行运算。即使有 10 个 GPU 核心，也只提供 100 个并行乘法器，剩余 100 次仍须等待。

但还有更深层的问题。权重 `w_0, w_1, ..., w_M` 存在**存储器**中，而不在计算单元内部。开始任何计算之前，必须先从存储器*取出*权重，再*传输*到 ALU：

```mermaid
flowchart LR
    MEM["🗄️ Memory<br/>(Weights stored here)"] -->|"Data Movement<br/>(Slow!)"| ALU["⚙️ Compute Unit<br/>(Fast!)"]
    INP["📥 Inputs"] --> ALU
    ALU --> OUT["📤 Result"]
    
    style MEM fill:#FF5722,color:#fff
    style ALU fill:#4CAF50,color:#fff
```

**瓶颈通常是数据搬运，而非计算本身。**即便 GPU 拥有数千个核心，也会花大量时间等待存储器中的数据到达。专用加速器通过以下方式解决：
- 将存储器放在**更靠近**计算单元的位置
- **复用**已经取出的数据
- 设计尽量减少总数据搬运量的**数据流**

---

## 4. 为什么推理硬件最重要

AI 有两个阶段：

| 阶段 | 发生什么 | 频率 | 典型平台 |
|:---|:---|:---|:---|
| **训练** | 模型从数据中学习 | 一次性（或较少发生） | 云端 GPU 集群 |
| **推理** | 训练好的模型作出预测 | 持续、实时 | 边缘设备、手机、服务器 |

**训练是一次性的事情，推理是日常业务。**

考虑一个服务 500 人的食堂人脸识别系统，每人每天吃 4 餐：
- **训练**：一次处理 500 张人脸 → GPU 上用 2 天 → 当年的训练完成
- **推理**：500 × 4 × 365 = **每年 730,000 次推理**，每次延迟要求小于 5 秒

因此，AI 硬件产业十分重视**推理加速器**：它们必须快速、节能，最好还能小到放入手机、摄像头、物联网传感器等边缘设备，而无需持续连接云端。

> **边缘计算**：在设备本地运行 AI 模型，无需互联网连接。这有利于降低延迟、保护隐私并提高可靠性。

---

## 5. AI 硬件性能指标

评估 AI 硬件时，关键指标如下：

### TOPS：每秒万亿次运算
- 衡量原始计算吞吐量
- 1 TOPS = 10¹² 次运算/秒
- 一次“运算”通常指一次乘法或一次加法

### FPS：每秒帧数
- 对视觉任务而言，即每秒能分类多少幅图像
- 直接体现实际应用价值

### GOPS/Watt：能效
- 每消耗一瓦功率，每秒能执行多少十亿次运算
- **边缘设备最关键的指标**
- 一个以 2W 功耗提供 4 TOPS 的设计可达到 2,000 GOPS/Watt

### 商用 AI 硬件对比

| 平台 | 性能 | 功耗 | 最适合 |
|:---|:---|:---|:---|
| Qualcomm Hexagon DSP | 52 TOPS | ~10W | 移动应用 |
| Apple Neural Engine（A17） | ~35 TOPS | ~6W | iPhone/iPad 设备端 AI |
| NVIDIA Jetson AGX | 275 TOPS | 60W | 机器人、自动驾驶车辆 |
| Google Edge TPU | 4 TOPS | 2W | 物联网、智能摄像头 |
| STM32 微控制器 | 462 MIPS | 0.36W | 超低功耗 TinyML |
| FPGA 加速器 | 2.7～3.8 TOPS | 12～60W | 研究、原型验证 |

> **关键趋势**：更高性能总要付出更多功耗。加速器设计的艺术在于尽量提高 TOPS，同时尽量降低瓦数。

---

## 6. 代码示例：测算计算需求

```python
def estimate_compute(input_size, num_layers, params_per_layer):
    """
    Estimate the total multiply-accumulate (MAC) operations
    for a simple feedforward neural network.
    """
    total_macs = 0
    current_size = input_size
    
    for i, output_size in enumerate(params_per_layer):
        # Each fully connected layer: input_size × output_size MACs
        layer_macs = current_size * output_size
        total_macs += layer_macs
        print(f"Layer {i+1}: {current_size} × {output_size} = {layer_macs:,} MACs")
        current_size = output_size
    
    print(f"\nTotal MACs: {total_macs:,}")
    print(f"Total FLOPs (≈2× MACs): {total_macs * 2:,}")
    
    # Estimate time on different platforms
    cpu_tops = 0.001  # 1 GOPS
    gpu_tops = 10     # 10 TOPS  
    asic_tops = 100   # 100 TOPS
    
    for name, tops in [("CPU", cpu_tops), ("GPU", gpu_tops), ("ASIC", asic_tops)]:
        time_sec = (total_macs * 2) / (tops * 1e12)
        print(f"{name}: {time_sec*1000:.4f} ms per inference")

# Example: A small network for image classification
# Input: 224×224×3 = 150,528 pixels
# Hidden layers: 1024, 512, 256
# Output: 10 classes
estimate_compute(150528, 4, [1024, 512, 256, 10])
```

---

## 核心要点

- **CPU** 通用性强，但缺少 AI 工作负载需要的并行性
- **GPU** 提供大规模并行能力，但功耗高，且存在存储瓶颈
- **FPGA** 提供折中方案：可重配置硬件与良好能效
- **ASIC/NPU** 效率最高，但只针对特定任务设计
- **计算与通信瓶颈**是核心挑战：数据无法足够快地到达时，再快的 ALU 也无用
- **推理**而非训练是专用硬件的主要目标，因为推理持续在边缘运行

---

## 练习题

### 题目 1：选择合适的平台

> **背景**：你是 AI 初创公司 *SmartLens* 的 CTO，公司正为电池供电的安防摄像头开发实时目标检测。摄像头必须对来自 640×480 传感器的图像以每秒 30 帧分类，CNN 模型每帧需要 5 亿次 MAC。
>
> **约束**：
> - 电池预算：持续功耗最大 3W
> - 每帧延迟：≤ 33 ms
> - 无互联网连接（完全在边缘运行）
> - 使用 50 Wh 电池必须运行 8 小时
>
> **任务**：
> - (a) 计算满足吞吐目标所需的最低 TOPS。[2]
> - (b) 本章列出的商用平台中，哪些能够满足功耗约束？说明理由。[2]
> - (c) 为什么基于 GPU 的方案（如 Jetson AGX）即使远超算力需求也不适用？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 最低 TOPS：
- 每帧 500M MAC × 每 MAC 2 FLOPs = 每帧 1 GFLOP
- 30 FPS 时：1 GFLOP × 30 = 30 GFLOPs = 0.03 TOPS

**(b)** 满足 ≤ 3W 的平台：
- **Google Edge TPU**：2W 下 4 TOPS ✅，算力超过需求 100 倍以上，且在功耗预算内
- **STM32 微控制器**：0.36W 下 462 MIPS ✅，在功耗预算内，但约 0.000462 TOPS；若不进行大量模型优化（量化、剪枝），可能无法满足实时要求
- 其他平台（Hexagon DSP 约 10W、Apple NE 约 6W、Jetson 约 60W）均超过 3W 预算 ❌

**(c)** Jetson AGX 的 275 TOPS 远超需求，但：
- 消耗 **60W**，是功耗预算的 20 倍
- 电池续航：50 Wh ÷ 60W = **0.83 小时**，远低于 8 小时要求
- 它面向持续供电的机器人/车辆，而非电池摄像头

</details>

### 题目 2：计算与通信分析

> **背景**：你正在为 *NeuroChip Inc* 设计具有 512 个输入的单个人工神经元。每个输入和权重均为 8 位整数。神经元执行 `y = f(Σ(x_i × w_i))`。
>
> **硬件规格**：
> - 64 个并行乘法器，每个时钟周期完成一次 8 位乘法
> - 时钟频率：1 GHz
> - 存储带宽：2 GB/s
>
> **任务**：
> - (a) 计算（乘加）需要多少个时钟周期？[1.5]
> - (b) 从存储器取出所有权重和输入需要多少字节？[1]
> - (c) 存储传输需要多久？该神经元受计算还是存储限制？[2.5]

<details>
<summary><b>解答</b></summary>

**(a)** 计算周期：
- 需要 512 次乘法，有 64 个乘法器
- 所需轮数：512 ÷ 64 = **8 个周期**完成乘法
- 511 次加法（可通过树形加法器流水化，每轮约 log₂(64) = 6 个周期）
- 总计算：**约 8 个周期**（由乘法轮数主导）

**(b)** 存储传输：
- 权重：512 × 1 字节 = 512 字节
- 输入：512 × 1 字节 = 512 字节
- **合计：1,024 字节**

**(c)** 存储传输时间：
- 1,024 字节 ÷ 2 GB/s = 1,024 ÷ (2 × 10⁹) = **512 ns**
- 计算时间：8 个周期 ÷ 1 GHz = **8 ns**
- 存储时间（512 ns）远大于计算时间（8 ns）
- **该神经元受存储限制**：等待数据的时间是计算时间的 64 倍。因此，加速器特别重视数据复用和片上存储。

</details>

### 题目 3：边缘与云端的权衡

> **背景**：*MediScan AI* 提供诊断影像服务，使用一个 1.1 亿参数的模型（类似 BERT-base）分析医院 X 光片。目前图像发送到云端 GPU 推理，公司正在考虑使用边缘 ASIC 在设备端推理。
>
> **已知**：
> - 云端推理：50 ms 延迟（其中网络往返 40 ms）
> - 边缘 ASIC 推理：15 ms 延迟、5W 功耗、每台 200 美元
> - 云端 GPU 成本：每次推理 0.001 美元
> - 医院每天处理 2,000 张 X 光片
>
> **任务**：
> - (a) 计算每年云端推理成本。[1]
> - (b) 假设电价为每 kWh 0.05 美元，边缘 ASIC 多少个月回本？[2]
> - (c) 除成本外，列出医院偏好边缘医学影像推理的两个原因。[2]

<details>
<summary><b>解答</b></summary>

**(a)** 年云端成本：
- 每天 2,000 次推理 × 365 天 × 0.001 美元 = **每年 730 美元**

**(b)** 边缘成本分析：
- ASIC 成本：200 美元（一次性）
- 每天用电：5W × 24h（假设始终开机）= 0.12 kWh/天
- 每天电费：0.12 × 0.05 美元 = 0.006 美元/天
- 年电费：0.006 美元 × 365 = **每年 2.19 美元**
- 每年节省云端成本：730 - 2.19 ≈ 728 美元
- 盈亏平衡：200 美元 ÷（730 美元/12 个月）≈ **3.3 个月**

**(c)** 边缘推理的非成本理由：
1. **患者数据隐私**：医学图像不离开医院网络，这对 HIPAA/GDPR 合规至关重要
2. **可靠性**：互联网中断时仍可推理，这对于无法保证连接稳定的医疗场景至关重要

</details>

---

译注：本章保留原文的教学假设及数值。MIPS 与 TOPS 不能脱离指令及运算定义直接等同；题目 2 的总周期还取决于归约结构和流水线调度，原文的 8 周期是简化估算。

[English](01_why_custom_hardware.md)
