# MAC 单元：每个加速器的核心

> **学习目标**
> - 理解乘加（MAC）操作及其为何主导 AI 工作负载
> - 用乘法器、加法器、寄存器等基本组件设计 MAC
> - 分析门数、面积与功耗等资源成本
> - 探索共享乘法器、流水线和多精度支持等 MAC 变体

---

## 1. 什么是 MAC 操作？

乘加（MAC）是所有神经网络计算中最重要的单项操作。每个神经元、卷积滤波器、注意力头最终都归结为：

```
accumulator = accumulator + (input × weight)
```

或者，从数学上说，具有 `M` 个输入的单神经元输出为：

```
y = Σ(x_i × w_i) + b    for i = 0, 1, ..., M-1
```

这就是 **M 次连续 MAC**：每个输入乘以权重，再不断累加。

> **类比**：MAC 像超市收银员。每件商品有单价（权重）和数量（输入），收银员相乘，并在收银机（累加器）上持续累计。最终总额就是神经元输出。

```mermaid
flowchart LR
    subgraph Neuron["Artificial Neuron"]
        X1["x₁"] --> |"× w₁"| SUM["Σ"]
        X2["x₂"] --> |"× w₂"| SUM
        X3["x₃"] --> |"× w₃"| SUM
        XN["xₘ"] --> |"× wₘ"| SUM
        SUM --> ACT["f(·)"]
        ACT --> Y["Output y"]
    end
    
    style SUM fill:#FF9800,color:#fff
    style ACT fill:#4CAF50,color:#fff
```

### 问题规模

下面的数量有助于理解 MAC 效率的重要性：

| 网络 | 每次推理 MAC 数 | 权重数 |
|:--------|:------------------|:--------|
| LeNet-5（数字识别） | ~60K | ~60K |
| AlexNet（图像分类） | ~720M | ~60M |
| VGG-16 | ~15.5B | ~138M |
| ResNet-50 | ~4.1B | ~25M |
| GPT-2（文本生成） | 每 token ~35B | ~1.5B |

VGG-16 一次推理需要 **155 亿次**乘加。每次 MAC 若耗时 1 ns，单次推理需要 15.5 秒，远不足以处理实时视频。因此需要**数千个 MAC 单元并行工作**。

---

## 2. MAC 单元剖析

### 框图

MAC 由三个核心组件连接为反馈环：

```mermaid
flowchart TD
    W["Weight<br/>Register"] --> MUL["✕ Multiplier"]
    X["Input<br/>Register"] --> MUL
    MUL --> |"product"| ADD["+ Adder"]
    ACC["Accumulator<br/>Register"] --> |"previous sum"| ADD
    ADD --> |"new sum"| ACC
    ACC --> |"output"| OUT["Result"]
    
    style MUL fill:#E53935,color:#fff
    style ADD fill:#2196F3,color:#fff
    style ACC fill:#4CAF50,color:#fff
```

**逐步操作（一个时钟周期）：**

1. **读取**：从权重寄存器取 `w`，从输入寄存器取 `x`
2. **相乘**：乘法器计算 `product = w × x`
3. **累加**：加法器计算 `new_sum = old_sum + product`
4. **保存**：结果写回累加寄存器
5. **重复**：下个周期加载下一对 `(w, x)`

`M` 周期后，累加器保存最终点积 `Σ(x_i × w_i)`。

### 硬件组件详解

对于 **8 位定点** MAC：

| 组件 | 功能 | 大小 | 面积估计 |
|:----------|:---------|:-----|:-------------|
| 权重寄存器 | 保存当前权重 | 8 触发器 | ~80 µm² |
| 输入寄存器 | 保存当前输入 | 8 触发器 | ~80 µm² |
| 乘法器 | 8×8 → 16 位乘积 | ~64 全加器 | ~500 µm² |
| 加法器 | 24 位累加 | ~24 全加器 | ~200 µm² |
| 累加寄存器 | 保存当前和 | 24 触发器 | ~240 µm² |
| **总计** | | | **~1,100 µm²** |

> **为什么用 24 位累加器？**8×8 乘法产生 16 位乘积，多次相加会增长。累加最多 256 个乘积时，为防溢出需 16 + log₂(256) = 16 + 8 = 24 位。

---

## 3. 从一个 MAC 到多个

### 单个 MAC：顺序处理

1 GHz 的单个 MAC 每秒执行**十亿次 MAC（1 GMAC/s）**。LeNet-5 推理（60K MAC）耗时：

```
60,000 / 1,000,000,000 = 0.00006 seconds = 60 µs ✓
```

VGG-16（155 亿 MAC）则需：

```
15,500,000,000 / 1,000,000,000 = 15.5 seconds ✗ (far too slow)
```

### 并行 MAC：阵列方法

解决办法是复制 MAC 单元：

```mermaid
flowchart TD
    subgraph Array["MAC Array (8 units)"]
        direction LR
        MAC1["MAC 1"] 
        MAC2["MAC 2"]
        MAC3["MAC 3"]
        MAC4["MAC ..."]
        MAC8["MAC 8"]
    end
    
    MEM["Memory<br/>(weights + inputs)"] --> Array
    Array --> SUM["Reduction<br/>Tree Adder"]
    SUM --> OUT["Final<br/>Result"]
    
    style Array fill:#FF9800,color:#fff
    style MEM fill:#607D8B,color:#fff
    style SUM fill:#4CAF50,color:#fff
```

8 个并行 MAC 可在 **1 周期**而非 8 周期完成长 8 的点积。

**扩展示例：**

| 并行 MAC 数 | VGG-16 推理时间 | 芯片面积（8 位） |
|:------------|:-------------------|:-----------|
| 1 | 15.5 秒 | ~1,100 µm² |
| 1,000 | 15.5 ms | ~1.1 mm² |
| 64,000（类似 TPU v1） | ~0.24 ms | ~70 mm² |

---

## 4. MAC 单元变体

### 4.1 流水线 MAC

简单 MAC 中，乘法器与加法器在一个周期内**依次**工作。乘法与加法合在一个周期使关键路径很长，从而限制时钟频率。

**流水线 MAC**在乘法器和加法器间插入寄存器：

```mermaid
flowchart LR
    subgraph Pipeline["Pipelined MAC (2-stage)"]
        W["w"] --> MUL["✕"]
        X["x"] --> MUL
        MUL --> |"Stage 1"| REG["Pipeline<br/>Register"]
        REG --> |"Stage 2"| ADD["+"]
        ACC["Acc"] --> ADD
        ADD --> ACC
    end
    
    style REG fill:#FF9800,color:#fff
```

**权衡**：
- ✅ 每级更短，时钟频率更高
- ❌ 增加 1 周期**延迟**，用于填充流水线
- ✅ 填满后**吞吐量**仍为每周期 1 MAC

神经网络通常连续执行数千次 MAC，额外 1 周期可忽略，更高时钟频率带来直接收益。

### 4.2 共享乘法器设计

面积严格受限时，如微控制器 TinyML，可让多条 MAC 流水线共享更少的乘法器：

```mermaid
flowchart TD
    subgraph Shared["Shared Multiplier (2 MACs share 1 multiplier)"]
        MUX["MUX<br/>(Time-share)"] --> MUL["✕ Multiplier"]
        
        W1["MAC 1:<br/>w₁, x₁"] --> MUX
        W2["MAC 2:<br/>w₂, x₂"] --> MUX
        
        MUL --> DEMUX["DEMUX"]
        DEMUX --> ADD1["+  Acc₁"]
        DEMUX --> ADD2["+  Acc₂"]
    end
    
    style MUL fill:#E53935,color:#fff
    style MUX fill:#FF9800,color:#fff
```

**权衡**：吞吐量减半，但在乘法器主导成本时（例如 16 位以上精度），可显著节省面积。

### 4.3 多精度 MAC

现代加速器用同一硬件支持**多种精度**：

```
One 16×16 multiplier can also work as:
  → Four 8×8 multipliers (process 4 INT8 MACs simultaneously)
  → Sixteen 4×4 multipliers (process 16 INT4 MACs simultaneously)
```

这解释了 NVIDIA Tensor Core 在不同精度下为何有不同 TOPS：

| 模式 | 乘法器用途 | 有效 MAC/周期 |
|:-----|:--------------|:-------------------|
| FP16 | 完整 16×16 | 1× |
| INT8 | 4 × 8×8 | 4× |
| INT4 | 16 × 4×4 | 16× |

---

## 5. 复用因子

MAC 效率最重要的指标之一是**复用因子**：每项取出的数据在丢弃前使用多少次。

考虑 4 输入、3 输出的全连接层：

```
y₁ = w₁₁·x₁ + w₁₂·x₂ + w₁₃·x₃ + w₁₄·x₄
y₂ = w₂₁·x₁ + w₂₂·x₂ + w₂₃·x₃ + w₂₄·x₄
y₃ = w₃₁·x₁ + w₃₂·x₂ + w₃₃·x₃ + w₃₄·x₄
```

每个输入 `x_i` 用于 **3 次不同 MAC**，每个输出一次。若 `x₁` 只读取一次再用三次，就为每个输入节省两次存储访问。

```mermaid
flowchart LR
    MEM["Memory"] --> |"Fetch x₁<br/>(once)"| BCAST["Broadcast<br/>to 3 MACs"]
    BCAST --> MAC1["MAC (y₁)"]
    BCAST --> MAC2["MAC (y₂)"]
    BCAST --> MAC3["MAC (y₃)"]
    
    style BCAST fill:#4CAF50,color:#fff
```

**输入复用因子** = 输出神经元数 = 3  
**权重复用因子** = 批大小（处理多个输入时）

> **关键认识**：复用因子决定设计是**受计算限制**（乘法器忙碌，理想）还是**受存储限制**（乘法器空闲等数据，不理想）。最大化复用是加速器首要优化目标。

---

## 6. 代码示例：MAC 单元模拟器

```python
def mac_unit_sim(weights, inputs, precision_bits=8):
    """
    Simulate a MAC unit processing a dot product,
    tracking operations and potential overflow.
    """
    assert len(weights) == len(inputs), "Dimension mismatch"
    
    # Fixed-point simulation
    scale = 2 ** (precision_bits // 2)  # Q4.4 for 8-bit
    max_val = 2 ** (precision_bits - 1) - 1
    min_val = -(2 ** (precision_bits - 1))
    
    # Quantize inputs
    w_quant = [max(min_val, min(max_val, round(w * scale))) for w in weights]
    x_quant = [max(min_val, min(max_val, round(x * scale))) for x in inputs]
    
    # MAC operation (accumulator has 2× precision to prevent overflow)
    acc_bits = precision_bits * 2 + 8  # Extra bits for accumulation
    accumulator = 0
    mac_count = 0
    
    print(f"{'Step':>4} | {'Weight':>8} | {'Input':>8} | {'Product':>10} | {'Accumulator':>12}")
    print("-" * 60)
    
    for i, (w, x) in enumerate(zip(w_quant, x_quant)):
        product = w * x
        accumulator += product
        mac_count += 1
        
        # Display scaled values
        w_real = w / scale
        x_real = x / scale
        prod_real = product / (scale * scale)
        acc_real = accumulator / (scale * scale)
        
        print(f"{i:4d} | {w_real:8.4f} | {x_real:8.4f} | {prod_real:10.4f} | {acc_real:12.4f}")
    
    final = accumulator / (scale * scale)
    exact = sum(w * x for w, x in zip(weights, inputs))
    
    print(f"\n{'Results':=^60}")
    print(f"  Fixed-point result: {final:.6f}")
    print(f"  Exact FP result:    {exact:.6f}")
    print(f"  Quantization error: {abs(final - exact):.6f}")
    print(f"  MAC operations:     {mac_count}")
    print(f"  Accumulator bits:   {acc_bits}")
    
    return final, mac_count

# Example: 8-input neuron
import random
random.seed(42)
weights = [random.gauss(0, 0.5) for _ in range(8)]
inputs = [random.gauss(0, 1.0) for _ in range(8)]

print("=== MAC Unit Simulation (Q4.4, 8-bit) ===\n")
result, ops = mac_unit_sim(weights, inputs, precision_bits=8)
```

---

## 7. 例题：资源预算

> **情境**：为 *NanoVision* 设计芯片，处理 512 输入、256 输出的全连接层，时钟 500 MHz，目标是 100 µs 内完成该层一次推理。

**步骤 1：统计总 MAC**

```
Total MACs = inputs × outputs = 512 × 256 = 131,072 MACs
```

**步骤 2：确定所需吞吐量**

```
Required MACs/sec = 131,072 / 100 µs = 131,072 / 0.0001 = 1.31 GMAC/s
```

**步骤 3：计算每时钟周期 MAC 数**

```
MACs/cycle = 1.31 GMAC/s ÷ 500 MHz = 2.62 → round up to 3 MACs/cycle minimum
```

**步骤 4：INT8 资源估计**

```
3 MAC units × 1,100 µm² each ≈ 3,300 µm² for compute
```

3 个 MAC 每周期处理 3 次，500 MHz 下为 1.5 GMAC/s，因此：

```
Inference time = 131,072 / 1,500,000,000 ≈ 87 µs ✓ (under 100 µs target)
```

**步骤 5：考虑数据复用**
- 每个输入 `x_i` 跨全部 256 输出复用，因子 256
- 每个权重每次推理用一次，因子 1；批处理时为 batch_size
- 策略：广播输入，流式传送权重

---

## 核心要点

- **MAC（乘加）**是神经网络硬件的基本操作，一切归结为大量 MAC
- MAC 包含反馈环中的**乘法器、加法器和累加寄存器**
- 一个 8 位定点 MAC 约占 1,100 µm²，可在芯片集成数千个
- **流水线**提高时钟频率，**并行 MAC 阵列**提高吞吐量
- **复用因子**决定设计受计算还是存储限制
- TPU 等真实加速器含 **65,536 个 MAC 单元**，满足现代神经网络吞吐需求

---

## 练习题

### 题目 1：MAC 阵列规模估算

> **背景**：*SpeechCore Inc.* 设计常开关键词检测芯片，每 10 ms 计算一次 256 元素点积（256 权重与 256 输入）。100 MHz 下每 MAC 耗时 1 周期。
>
> **任务**：
> - (a) 每次推理有多少可用周期？[1]
> - (b) 最少需要多少并行 MAC？[1.5]
> - (c) INT8 MAC 每个 1,100 µm²，计算面积限 0.5 mm²，可放几个？够吗？[2]
> - (d) 若改用每个 15,000 µm² 的 FP32 MAC，可放几个？仍满足时限吗？[1.5]

<details>
<summary><b>解答</b></summary>

**(a)** 可用周期：
- 100 MHz = 每秒 1 亿周期
- 10 ms = 0.01 秒
- 100M × 0.01 = **1,000,000 周期**

**(b)** 最少 MAC：
- 需 256 MAC，有 1,000,000 周期
- 256/1,000,000 = 0.000256，向上取整，**1 个就够**
- 100 MHz 下仅需 256 周期 = 2.56 µs，远小于 10 ms

**(c)** INT8 容量：
- 0.5 mm² = 500,000 µm²
- 500,000/1,100 = **454 个 MAC**
- 远多于所需 1 个。剩余能力可用于同时处理多层、降低至亚微秒延迟、支持未来更大模型

**(d)** FP32 容量：
- 500,000/15,000 = **33 个 MAC**
- 仍足够，但 MAC 数少约 **13 倍**
- 轻松满足时限，未来模型扩展余量却小得多

</details>

### 题目 2：流水线权衡

> **背景**：*ChipLogic* 的非流水线 MAC 有：
> - 乘法器延迟 3 ns
> - 加法器延迟 2 ns
> - 寄存器建立时间 0.5 ns
>
> 正考虑两级流水线，第一级乘法、第二级加法。
>
> **任务**：
> - (a) 非流水线最高时钟频率？[1.5]
> - (b) 流水线最高时钟频率？[1.5]
> - (c) 对长 1024 的点积，计算两设计总延迟。[2]
> - (d) 哪个吞吐量更高？高几倍？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 非流水线：
- 关键路径 3 + 2 + 0.5 = 5.5 ns
- 最高频率 1/5.5 ns = **181.8 MHz**

**(b)** 流水线：
- 第一级：3 + 0.5 = 3.5 ns
- 第二级：2 + 0.5 = 2.5 ns
- 时钟周期 max(3.5,2.5) = **3.5 ns**
- 最高频率 **285.7 MHz**

**(c)** 1024 次 MAC：
- 非流水线：1024 × 5.5 ns = **5,632 ns = 5.63 µs**
- 流水线：(1024+1) × 3.5 ns = **3,587.5 ns = 3.59 µs**
- 多 1 周期用于填充

**(d)** 吞吐量：
- 非流水线：181.8 MMAC/s
- 流水线：285.7 MMAC/s
- 比值 285.7/181.8 = **1.57 倍**

</details>

### 题目 3：复用因子分析

> **背景**：*TensorLab* 处理 1024 输入 → 512 输出的全连接层，批大小为 8，同时处理 8 张图。
>
> **任务**：
> - (a) 整批共多少 MAC？[1]
> - (b) 每个输入与权重的复用因子分别是多少？[2]
> - (c) 存储访问能耗为一次 MAC 的 50 倍，完全无复用时，存储占总能耗多少？[2]
> - (d) 完美复用、每项数据仅读一次时，新存储能耗占比多少？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 总 MAC：
- 每图 1024 × 512 = 524,288
- 8 图：524,288 × 8 = **4,194,304 MAC**

**(b)** 复用因子：
- 每个**输入**跨全部 512 输出使用，因子 **512**
- 每个**权重**跨全部 8 图使用，因子 **8**

**(c)** 无复用（最坏情况）：
- 每 MAC 从存储器取 2 操作数
- 总访问：4,194,304 × 2 = 8,388,608
- MAC 能耗：4,194,304 × 1 = 4,194,304 单位
- 存储能耗：8,388,608 × 50 = 419,430,400 单位
- 总计 423,624,704
- **存储占 419,430,400 / 423,624,704 = 99.0%**
- 无复用时，99% 能量花在存储访问上

**(d)** 完美复用：
- 独立输入：1024 × 8 = 8,192，各读一次
- 独立权重：1024 × 512 = 524,288，各读一次
- 总访问 532,480
- 存储能耗：532,480 × 50 = 26,624,000
- 总能耗：4,194,304 + 26,624,000 = 30,818,304
- **存储占比 86.4%**
- 存储仍占主导，但总能耗降低 **13.7 倍**

</details>

---

译注：原文各模型 MAC 数可能混用了 FLOPs 和 MAC 口径，比较时应统一一次 MAC 是否算两次运算。8 个 MAC 的点积仍需归约，不能无条件视为单周期输出。普通 16×16 乘法器不能自动拆成四个独立 8×8 乘法器，多精度模式需专门的可分解电路与控制支持，表中倍率并非通用硬件定律。面积及位宽为教学示例。

[← 数值表示](01_number_representations.zh-CN.md) | [下一章：卷积运算 →](03_convolution_arithmetic.zh-CN.md)

[English](02_mac_operations.md)
