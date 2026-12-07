# 硬件中的矩阵乘法：每个 AI 加速器的核心

> **学习目标**
> - 理解矩阵乘法为何是所有 AI 工作负载的计算瓶颈
> - 使用并行乘法器与加法树设计向量点积硬件
> - 从一维向量扩展到二维矩阵乘法架构
> - 分析资源需求：向量 O(N)、矩阵向量 O(N²)、矩阵矩阵 O(N³)
> - 认识 GPU、TPU 和专用加速器优化的正是这些计算

---

## 1. 为什么矩阵乘法如此重要

几乎每种 AI 计算都可归结为矩阵乘法：

| AI 操作 | 实质 |
|:---|:---|
| 全连接层推理 | 矩阵 × 向量 |
| 卷积层（im2col） | 矩阵 × 矩阵 |
| 注意力机制（Transformer） | 矩阵 × 矩阵 × 矩阵 |
| PCA（协方差计算） | 矩阵 × 矩阵转置 |
| 线性回归推理 | 向量点积 |

> **要点**：矩阵乘法快，AI 就能快。因此从 Google TPU 到 Nvidia Tensor Core，各种专用加速器本质上都是矩阵乘法引擎。

```mermaid
flowchart TD
    subgraph AI["🧠 AI Algorithms"]
        FC["Fully-Connected<br/>Layers"]
        CONV["Convolution<br/>Layers"]
        ATT["Attention<br/>Mechanism"]
        PCA["PCA /<br/>Dimensionality Reduction"]
    end
    
    FC & CONV & ATT & PCA --> MM["⚡ Matrix Multiplication"]
    
    MM --> HW["🔧 Hardware<br/>Accelerator"]
    
    style MM fill:#F44336,color:#fff
    style HW fill:#4CAF50,color:#fff
```

---

## 2. 向量点积：基本运算

最简单的矩阵乘法形式是两个向量的**点积**：

```
a · b = a₁×b₁ + a₂×b₂ + ... + aₙ×bₙ = Σ(aᵢ × bᵢ)
```

这也称为**乘加（MAC）**：将对应元素相乘，再累加结果。

### 2.1 软件实现

```python
def dot_product(a, b):
    """Vector dot product — the fundamental AI operation."""
    assert len(a) == len(b), "Vectors must be same length"
    result = 0
    for i in range(len(a)):
        result += a[i] * b[i]  # One MAC operation
    return result

# Example: Linear regression inference
weights = [0.5, -0.3, 0.8, 0.1, -0.6]
inputs  = [1.2,  3.4, 0.7, 2.1,  0.9]
prediction = dot_product(weights, inputs)
print(f"Prediction: {prediction:.2f}")  # 0.11
```

### 2.2 硬件：完全并行的点积

对于 N 维向量，完全并行硬件使用：
- **N 个乘法器**，全部同时工作
- 一棵具有 **⌈log₂ N⌉ 层**的加法树

```mermaid
flowchart TD
    subgraph VEC1["Vector A"]
        A1["a₁"] 
        A2["a₂"]
        A3["a₃"]
        A4["a₄"]
    end
    
    subgraph VEC2["Vector B"]
        B1["b₁"]
        B2["b₂"]
        B3["b₃"]
        B4["b₄"]
    end
    
    A1 & B1 --> M1["a₁ × b₁"]
    A2 & B2 --> M2["a₂ × b₂"]
    A3 & B3 --> M3["a₃ × b₃"]
    A4 & B4 --> M4["a₄ × b₄"]
    
    M1 & M2 --> ADD1["+"]
    M3 & M4 --> ADD2["+"]
    
    ADD1 & ADD2 --> ADD3["+"]
    ADD3 --> DOT["a · b"]
    
    style DOT fill:#4CAF50,color:#fff
```

**N 维点积的资源数量**：

| 组件 | 数量 | 延迟贡献 |
|:---|:---|:---|
| 乘法器 | N | 1 个乘法级 |
| 加法器 | N − 1 | ⌈log₂ N⌉ 个加法级 |
| 寄存器 | ~2N | 流水缓冲 |
| **总延迟** | — | **1 + ⌈log₂ N⌉ 周期** |

N = 8 时：8 个乘法器、7 个加法器，延迟 = 1 + 3 = 4 周期。

若 CPU 只有 1 个 ALU，同一计算需 **2N − 1 = 15 周期**，即顺序执行 8 次乘法和 7 次加法。

```python
import math

def dot_product_hardware_analysis(n):
    """Analyze hardware resources for a parallel dot product unit."""
    multipliers = n
    adders = n - 1
    latency_hw = 1 + math.ceil(math.log2(n))  # parallel
    latency_cpu = 2 * n - 1  # sequential
    speedup = latency_cpu / latency_hw
    
    print(f"Vector dimension: {n}")
    print(f"  Multipliers: {multipliers}")
    print(f"  Adders:      {adders}")
    print(f"  HW Latency:  {latency_hw} cycles")
    print(f"  CPU Latency: {latency_cpu} cycles")
    print(f"  Speedup:     {speedup:.1f}×")

dot_product_hardware_analysis(8)
# Vector dimension: 8
#   Multipliers: 8
#   Adders:      7
#   HW Latency:  4 cycles
#   CPU Latency: 15 cycles
#   Speedup:     3.8×

dot_product_hardware_analysis(512)
# Vector dimension: 512
#   Multipliers: 512
#   Adders:      511
#   HW Latency:  10 cycles
#   CPU Latency: 1023 cycles
#   Speedup:     102.3×
```

---

## 3. 矩阵向量乘法

一次矩阵向量乘法并行计算 **M 个点积**：

```
y = W · x

where W is M×N matrix, x is N×1 vector, y is M×1 vector
```

每个输出 `yᵢ` 都是 W 第 `i` 行与向量 x 的点积：

```
y₁ = W[1,:] · x
y₂ = W[2,:] · x
...
yₘ = W[M,:] · x
```

### 3.1 硬件架构

```mermaid
flowchart LR
    subgraph Input["📥 Input Vector x"]
        X["x₁, x₂, ..., xₙ<br/>(broadcast to all rows)"]
    end
    
    subgraph Compute["⚙️ M Parallel Dot Product Units"]
        DP1["VDP: W[1,:] · x → y₁"]
        DP2["VDP: W[2,:] · x → y₂"]
        DP3["VDP: W[3,:] · x → y₃"]
        DPM["VDP: W[M,:] · x → yₘ"]
    end
    
    X --> DP1 & DP2 & DP3 & DPM
    
    subgraph Output["📤 Output Vector y"]
        Y["y₁, y₂, ..., yₘ"]
    end
    
    DP1 & DP2 & DP3 & DPM --> Y
    
    style X fill:#FF9800,color:#fff
    style Y fill:#4CAF50,color:#fff
```

**完全并行的资源**：

| 组件 | 数量 | 原因 |
|:---|:---|:---|
| 乘法器 | **M × N** | 每点积 N 个，共 M 个点积 |
| 加法器 | **M × (N−1)** | 每点积 N−1 个 |
| MAC 单元总数 | **M × N** | 每 MAC = 1 乘法器 + 1 加法器 |
| 延迟 | **1 + ⌈log₂ N⌉** | 与单个点积相同！ |

> **关键认识**：延迟不随 M 增长！M 个点积全部并行执行。以**面积**（更多乘法器）换取**时间**（恒定延迟），这正是全连接层推理的形式。

---

## 4. 矩阵矩阵乘法

完整矩阵乘法 **C = A × B**：A 为 M×K，B 为 K×N，输出 C 为 M×N。

每个 `C[i,j]` 是 A 第 `i` 行与 B 第 `j` 列的点积：

```
C[i,j] = Σₖ A[i,k] × B[k,j]
```

### 4.1 资源爆炸

完全并行实现需要：

| 组件 | 数量 | 64×64 矩阵情形 |
|:---|:---|:---|
| 乘法器 | M × N × K | 64³ = 262,144 |
| 加法器 | M × N × (K−1) | 64² × 63 = 258,048 |
| 总操作 | **O(M × N × K)** = **O(N³)** | 约 500,000 个单元 |

**根本挑战**在于矩阵乘法需要 O(N³) 次运算，而完全并行化就需要 O(N³) 硬件。即使在 5nm 工艺下，大矩阵也很快变得不可行。

### 4.2 实用方案：分块与复用

实际加速器不会构建 O(N³) 硬件，而是使用**固定大小的计算阵列**，按**块**处理矩阵：

```mermaid
flowchart TD
    subgraph BigMat["📊 Full 256×256 Matrix Multiply"]
        T1["Tile 1<br/>64×64"] 
        T2["Tile 2<br/>64×64"]
        T3["Tile 3<br/>64×64"]
        T4["...more<br/>tiles"]
    end
    
    subgraph HW["⚙️ Fixed Hardware: 64×64 Compute Array"]
        ARR["64×64 MAC Array<br/>= 4,096 MACs"]
    end
    
    T1 -->|"cycle 1-k"| ARR
    T2 -->|"cycle k+1 to 2k"| ARR
    T3 -->|"cycle 2k+1 to 3k"| ARR
    
    ARR --> OUT["📤 Partial results<br/>accumulated"]
    
    style ARR fill:#2196F3,color:#fff
```

**例子**：Google TPU v1 配备 **256×256 脉动阵列**，共 65,536 个 MAC 单元。矩阵大于 256 时采用分块计算。

模块 4（加速器架构）将详细介绍分块策略。

---

## 5. 实际案例：线性回归硬件

线性回归推理是一次矩阵向量乘法：

```
y = W·x + b
```

对于含 15 项特征的模型：

```mermaid
flowchart TD
    subgraph Inputs["📥 15 Input Features"]
        X0["x₀"] & X1["x₁"] & X2["x₂"] & X3["..."] & X14["x₁₄"]
    end
    
    subgraph Weights["📦 Stored Weights (from Memory)"]
        W0["w₀"] & W1["w₁"] & W2["w₂"] & W3_["..."] & W14["w₁₄"]
    end
    
    X0 & W0 --> M0["×"]
    X1 & W1 --> M1["×"]
    X2 & W2 --> M2["×"]
    X14 & W14 --> M14["×"]
    
    M0 & M1 --> A1["+"]
    M2 & M14 --> A2["+"]
    A1 & A2 --> A3["+"]
    A3 --> BIAS["+b"]
    BIAS --> Y["ŷ (prediction)"]
    
    style Y fill:#4CAF50,color:#fff
```

实际实现中的硬件信号：
- **`enable`**：通知硬件开始计算
- **`ready`**：表示输出有效的状态信号
- **权重存储器**：保存 W₀ 至 W₁₄ 和偏置的小型片上存储器

单 ALU CPU：15 次乘法 + 14 次加法 + 1 次偏置加法 = **30 次顺序操作**。

专用硬件：15 次并行乘法 + ⌈log₂ 15⌉ = 4 个加法级 + 1 次偏置加法 = **6 周期**。

**一个简单、小型设计即可加速 5 倍。**

---

## 6. 存储挑战

矩阵规模增大后，瓶颈从**计算**转向**存储**：

```mermaid
flowchart LR
    subgraph Memory["💾 Off-chip DRAM"]
        DATA["Matrices A, B<br/>(large, slow)"]
    end
    
    subgraph Bus["🔗 Memory Bus"]
        BW["Bandwidth:<br/>~50 GB/s"]
    end
    
    subgraph Chip["🔲 Accelerator Chip"]
        SRAM["On-chip SRAM<br/>(small, fast)"]
        MAC["MAC Array<br/>(very fast)"]
    end
    
    DATA -->|"slow transfer"| Bus
    Bus --> SRAM
    SRAM -->|"fast access"| MAC
    
    style Bus fill:#F44336,color:#fff
    style MAC fill:#4CAF50,color:#fff
```

**问题**：即使 MAC 阵列 10 ns 就能处理数据，从 DRAM 加载数据也要 50 ns 以上。计算单元空闲等待数据，称为**受存储限制**。

这一瓶颈解释了为什么：
1. 加速器尽量增加**片上 SRAM**，缓存频繁访问的数据
2. 精心设计**数据复用**策略，每个载入元素在丢弃前使用多次
3. **数据流架构**（模块 4）通过组织计算，减少数据搬运

> **经验法则**：现代加速器用于**存储**与**数据路由**的晶体管多于**计算**。MAC 阵列通常不到芯片面积的 30%，其余是存储层次与互连。

---

## 核心要点

- **矩阵乘法是普遍瓶颈**，各种 AI 工作负载都可归结于它
- 长 N 的**向量点积**需要 N 个乘法器和 ⌈log₂ N⌉ 层加法树
- 扩展为**矩阵向量**乘法时，资源数量乘以行数 M
- 完全并行的**矩阵矩阵**乘法需要 O(N³) 资源，实践中用固定阵列分块解决
- **存储带宽**往往比计算更限制性能，数据须从慢速 DRAM 传至快速片上单元
- 实际加速器平衡**计算资源**（MAC）、**存储层次**（SRAM/缓存）与**数据搬运**（总线/互连）

---

## 练习题

### 题目 1：点积单元设计

> **背景**：*VoiceAI Systems* 需要处理长度 64 的 FP32 音频特征向量的硬件点积单元。
>
> **任务**：
> - (a) 完全并行设计需多少乘法器和加法器？[1]
> - (b) 延迟多少时钟周期？500 MHz 时对应多少时间？[2]
> - (c) 每个 FP32 乘法器用 500 LUT、加法器用 200 LUT，总 LUT 数多少？能放进 200K-LUT FPGA 吗？[2]

<details>
<summary><b>解答</b></summary>

**(a)** 组件：
- 乘法器：**64 个**
- 加法器：64 − 1 = **63 个**，组织为树

**(b)** 延迟：
- 1 乘法级 + ⌈log₂ 64⌉ = 6 加法级 = **7 周期**
- 500 MHz 下：7 × (1/500M) = 7 × 2 ns = **14 ns**

**(c)** LUT 数：
- 乘法器：64 × 500 = 32,000
- 加法器：63 × 200 = 12,600
- **总计 44,600 LUT**
- 200K-LUT FPGA 占用率：44,600 / 200,000 = **22.3%**
- **✅ 可以轻松容纳**，剩余 77.7% 用于控制逻辑、存储接口和其他功能

</details>

### 题目 2：全连接层加速器

> **背景**：*PathsalaAI* 为含 512 个输入神经元、128 个输出神经元的全连接层设计硬件加速器，所有值均为 FP32。
>
> **任务**：
> - (a) 每次推理共需多少 MAC？[1]
> - (b) 方案 A：完全并行，需要多少乘法器？若每个用 500 LUT，在 1M-LUT FPGA 上可行吗？[2]
> - (c) 方案 B：用 64 乘法器点积单元分时复用。每个输出需多少周期？128 个输出总计多少？[2]
> - (d) 比较方案 A、B 的延迟与资源用量。[2]

<details>
<summary><b>解答</b></summary>

**(a)** MAC 数：
- 每个输出计算长度 512 的点积，即 **512 MAC**
- 共 128 × 512 = **65,536 次 MAC**

**(b)** 方案 A，完全并行：
- 乘法器：128 × 512 = **65,536 个**
- LUT：65,536 × 500 = **32,768,000（32.8M）**
- 可用 1M LUT
- **❌ 不可行**，需要可用资源的 32.8 倍

**(c)** 方案 B，分时复用：
- 用 64 个乘法器计算长度 512 的点积
- 每点积需 ⌈512/64⌉ = 8 轮乘法与累加
- 每神经元延迟：8 ×（1 乘法 + 1 累加）≈ **16 周期**
- 顺序完成 128 个神经元：128 × 16 = **2,048 周期**

**(d)** 对比：

| 指标 | 方案 A（完全并行） | 方案 B（分时复用） |
|:---|:---|:---|
| 乘法器 | 65,536 | 64 |
| LUT | 32.8M ❌ | 32,000 ✅ |
| 延迟 | ~10 周期 | ~2,048 周期 |
| 能否放入 FPGA？ | 否 | 是（3.2% 占用） |
| 吞吐量 | 每 10 周期 1 次推理 | 每 2,048 周期 1 次推理 |

**权衡**：方案 B 资源少 1024 倍，但耗时约 200 倍。折中方案如 4 个并行点积单元（256 乘法器）需 512 周期，相对 B 加速 4 倍，FPGA 占用仅 12.8%。

</details>

### 题目 3：存储带宽瓶颈

> **背景**：*CloudEdge* 有一款含 128×128 MAC 阵列、运行于 1 GHz 的矩阵乘法加速器。芯片有 256 KB 片上 SRAM，通过 50 GB/s 总线连接片外 DRAM。
>
> **任务**：
> - (a) 阵列每秒可执行多少 MAC？[1]
> - (b) 对 FP32 数据，每秒需供应多少字节才能满负载运行？[2]
> - (c) 50 GB/s 总线能否支持？若不能，最大 MAC 利用率多少？[2]

<details>
<summary><b>解答</b></summary>

**(a)** MAC 吞吐量：
- 阵列：128 × 128 = 16,384 MAC
- 1 GHz 下每周期执行一组 MAC
- **16,384 × 10⁹ = 16.384 TMAC/s**（每秒万亿次 MAC）

**(b)** 数据需求：
- 每 MAC 需要两个输入（1 权重、1 激活），每个 4 字节
- 无复用：16,384 × 2 × 4 × 1 GHz = **131 TB/s**
- 完美复用（每权重用 128 次）：16,384 × 2 × 4 / 128 ≈ **1.024 TB/s**
- 现实复用可使需求约为 **50～200 GB/s**，取决于策略

**(c)** 总线分析：
- 可用带宽 50 GB/s
- 即使良好复用后需 100 GB/s，也只能供应 50/100 = **50% 所需数据**
- **最大 MAC 利用率约 50%**，实际仅 8.192 TMAC/s
- 这称为**受存储限制**，算力超过存储供给能力
- 方案：充分利用 SRAM、实现分块等数据复用，并使用可提供 1 TB/s 以上带宽的 HBM

</details>

---

译注：以上资源、周期和利用率均沿用原文教学模型。题目 2 的 32,000 LUT 仅计乘法器，尚未包括加法与控制；16 周期也忽略了具体归约与流水线成本。题目 3 的 50% 以额外假设的 100 GB/s 为前提，不能仅由题设唯一推出。点积代码给出的数值按实际计算为 -0.19，而非注释中的 0.11。

[English](03_matrix_multiplication_hardware.md)
