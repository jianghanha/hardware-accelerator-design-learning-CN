# 硬件中的数值表示

> **学习目标**
> - 理解实数如何以 IEEE 754 和定点格式存储于数字硬件
> - 比较浮点与定点的面积、功耗和精度权衡
> - 说明推理加速器为何普遍偏好定点运算
> - 初步理解量化如何连接模型准确率与硬件效率

---

## 1. 根本问题

神经网络每个权重、偏置和激活都是**实数**，如 `0.025`、`-3.14`、`127.5`，而硬件只理解**比特**，即零和一。

问题看似简单：*如何仅用 0 和 1 表示 `0.025`？*

答案决定加速器的一切：
- 每个乘法器占用**多少芯片面积**
- 每次运算消耗**多少能量**
- 芯片计算**多快**
- 结果**多准确**

> **类比**：数值表示像选择测量工具。激光测距仪（浮点数）可高精度测量毫米到千米，但昂贵、耗电；毫米刻度直尺（定点数）便宜、快速，却受量程和分辨率限制。对多数 AI 推理，直尺已足够。

---

## 2. IEEE 754 浮点数

### 工作方式

IEEE 754 是计算机表示实数的通用标准。32 位浮点数（FP32）含三个字段：

```
┌──────┬──────────────┬─────────────────────────────┐
│ Sign │   Exponent   │         Mantissa            │
│ 1bit │   8 bits     │         23 bits             │
└──────┴──────────────┴─────────────────────────────┘
```

数值按下式计算：

```
value = (-1)^sign × 2^(exponent - 127) × (1 + mantissa)
```

### 例题：表示 0.025

将 `0.025` 转为 IEEE 754 FP32：

1. **符号**：正 → `0`
2. **转二进制**：0.025 = 0.00000110011...（循环）
3. **规格化**：1.10011... × 2⁻⁶
4. **指数**：-6 + 127 = 121 → `01111001`
5. **尾数**：`10011001100110011001100`（23 位，截断）

```
Result: 0 01111001 10011001100110011001100
```

### 硬件成本

对加速器而言，关键在于：

```mermaid
flowchart TD
    subgraph FP32["FP32 Multiplier"]
        A["Exponent<br/>Adder (8-bit)"]
        B["Mantissa<br/>Multiplier (24×24)"]
        C["Normalizer<br/>& Rounder"]
        A --> D["Combine"]
        B --> D
        C --> D
    end
    
    style FP32 fill:#E53935,color:#fff
```

FP32 乘法器需要：
- 一个用于尾数的 **24×24 整数乘法器**，这是最大组件
- 一个计算指数的 **8 位加法器**
- 将结果调回标准形式的**规格化单元**
- 处理截断的**舍入单元**

> **关键认识**：仅 24×24 乘法器就需要约 576 个按树形排列的单位全加器，这是浮点运算面积和功耗的主要成本。

### 浮点格式速览

| 格式 | 总位数 | 指数 | 尾数 | 动态范围 | 硬件成本 |
|:-------|:-----------|:---------|:---------|:--------------|:-------------|
| FP32 | 32 | 8 | 23 | ±3.4 × 10³⁸ | 很高 |
| FP16 | 16 | 5 | 10 | ±6.5 × 10⁴ | 高 |
| BF16 | 16 | 8 | 7 | ±3.4 × 10³⁸ | 中高 |

**BFloat16（BF16）**值得关注：保留 FP32 的指数范围，将尾数从 23 位减至 7 位。它以便宜得多的乘法器提供相同量级的动态范围，因而广泛用于训练。

---

## 3. 定点表示

### 核心思想

定点表示采用不同方法：不使用浮动指数，而是在设计时**固定小数点位置**，从而省去指数逻辑、规格化和舍入单元。

定点数就是隐含缩放因子的整数。

### Q 格式记法

最常见的记法为 **Qm.n**：
- `m` = 整数部分位数，含符号位
- `n` = 小数部分位数

例如 **Q8.8** 共使用 16 位：

```
┌──────────────────┬──────────────────┐
│   Integer Part   │  Fractional Part │
│     8 bits       │     8 bits       │
└──────────────────┴──────────────────┘
         ↑
    Implied decimal point
```

### 转换为定点数

在 Q8.8 中表示 `0.025`：

1. 乘以 2⁸（256）：`0.025 × 256 = 6.4`
2. 舍入为 `6`
3. 按整数 `00000110` 保存

还原：`6 / 256 = 0.0234375`，接近但不等于 0.025。

**量化误差**为 `|0.025 - 0.0234375| = 0.0015625`。

### Q 格式属性

| 格式 | 总位数 | 范围 | 分辨率 | 乘法器成本 |
|:-------|:-----------|:------|:-----------|:----------------|
| Q8.8 | 16 | ±127 | 1/256 ≈ 0.004 | 16×16，低 |
| Q4.4 | 8 | ±7 | 1/16 = 0.0625 | 8×8，很低 |
| Q16.16 | 32 | ±32767 | 1/65536 ≈ 0.00002 | 32×32，高 |
| Q1.7 | 8 | ±1 | 1/128 ≈ 0.008 | 8×8，很低 |

### 硬件优势

```mermaid
flowchart LR
    subgraph Fixed["Fixed-Point Multiplier"]
        X["Input A<br/>(integer)"] --> MUL["Integer<br/>Multiplier"]
        Y["Input B<br/>(integer)"] --> MUL
        MUL --> SHIFT["Right Shift<br/>(divide by 2^n)"]
        SHIFT --> OUT["Result"]
    end
    
    style Fixed fill:#4CAF50,color:#fff
```

定点乘法器只是**整数乘法器**后接**右移**，补偿小数缩放；无需指数逻辑、规格化和舍入单元。

**节省十分显著：**

| 组件 | FP32 | 定点（Q8.8） | 节省 |
|:----------|:-----|:--------------------|:--------|
| 乘法器尺寸 | 24×24 位 | 16×16 位 | 面积约减半 |
| 指数加法器 | 有 | 无 | 消除 |
| 规格化单元 | 有 | 无 | 消除 |
| 舍入单元 | 有 | 无 | 消除 |
| 每次乘法能耗 | ~5 pJ | ~0.5 pJ | ~10 倍 |

---

## 4. 为什么推理偏好定点

训练神经网络需要浮点数，因为：
- 梯度可能极小（10⁻⁸）或极大
- 权重更新需要高精度才能收敛
- FP32 的动态范围可避免下溢/上溢

推理则不同：
- 权重**已经训练好**，范围已知
- 激活值位于可预测边界内
- 微小精度损失（±0.5%）很少影响分类准确率

这创造了机会：如果**预先知道所有数值的范围**，就可以选择恰好覆盖范围、分辨率足够的定点格式。

```mermaid
flowchart TD
    A["Train Model<br/>(FP32, GPU)"] --> B["Analyze Value Ranges<br/>(Calibration)"]
    B --> C["Choose Q Format<br/>(e.g., Q4.4 or Q8.8)"]
    C --> D["Convert Weights<br/>(Quantize)"]
    D --> E["Deploy on<br/>Fixed-Point Accelerator"]
    
    style A fill:#FF9800,color:#fff
    style E fill:#4CAF50,color:#fff
```

> **关键认识**：良好量化的 INT8 模型在定点加速器上运行，相比同一模型的 FP32 版本可获得 **4 倍吞吐量**与 **10 倍能效**，准确率损失通常小于 1%。

---

## 5. 代码示例：精度影响模拟器

```python
import numpy as np

def simulate_fixed_point(values, integer_bits, frac_bits):
    """
    Simulate fixed-point quantization and measure error.
    
    Args:
        values: numpy array of floating-point values
        integer_bits: bits for integer part (including sign)
        frac_bits: bits for fractional part
    
    Returns:
        quantized values, mean absolute error, max absolute error
    """
    total_bits = integer_bits + frac_bits
    scale = 2 ** frac_bits
    
    # Compute representable range
    max_val = (2 ** (total_bits - 1) - 1) / scale
    min_val = -(2 ** (total_bits - 1)) / scale
    
    # Quantize: scale → round → clip → unscale
    scaled = np.round(values * scale)
    clipped = np.clip(scaled, -2**(total_bits-1), 2**(total_bits-1) - 1)
    quantized = clipped / scale
    
    # Compute errors
    errors = np.abs(values - quantized)
    mae = np.mean(errors)
    max_err = np.max(errors)
    
    print(f"Q{integer_bits}.{frac_bits} ({total_bits}-bit):")
    print(f"  Range: [{min_val:.4f}, {max_val:.4f}]")
    print(f"  Resolution: {1/scale:.6f}")
    print(f"  Mean Absolute Error: {mae:.6f}")
    print(f"  Max Absolute Error:  {max_err:.6f}")
    print(f"  Multiplier size:     {total_bits}×{total_bits} bits")
    print()
    
    return quantized, mae, max_err

# Simulate typical neural network weight distribution
np.random.seed(42)
weights = np.random.randn(1000) * 0.5  # mean=0, std=0.5

print("=== Weight Quantization Analysis ===\n")
print(f"Original weights: mean={weights.mean():.4f}, "
      f"std={weights.std():.4f}, "
      f"range=[{weights.min():.4f}, {weights.max():.4f}]\n")

# Compare different fixed-point formats
for int_bits, frac_bits in [(4, 4), (8, 8), (1, 7), (1, 15)]:
    simulate_fixed_point(weights, int_bits, frac_bits)
```

**预期输出：**

```
=== Weight Quantization Analysis ===

Original weights: mean=0.0146, std=0.4872, range=[-1.7388, 1.7359]

Q4.4 (8-bit):
  Range: [-8.0000, 7.9375]
  Resolution: 0.062500
  Mean Absolute Error: 0.015924
  Max Absolute Error:  0.031250
  Multiplier size:     8×8 bits

Q8.8 (16-bit):
  Range: [-128.0000, 127.9961]
  Resolution: 0.003906
  Mean Absolute Error: 0.001001
  Max Absolute Error:  0.001953
  Multiplier size:     16×16 bits

Q1.7 (8-bit):
  Range: [-1.0000, 0.9922]
  Resolution: 0.007812
  Mean Absolute Error: 0.002697
  Max Absolute Error:  0.742188    ← Overflow! Weights > 1.0 get clipped
  Multiplier size:     8×8 bits

Q1.15 (16-bit):
  Range: [-1.0000, 0.9999]
  Resolution: 0.000031
  Mean Absolute Error: 0.000011
  Max Absolute Error:  0.738831    ← Still overflow, but fractional precision is excellent
  Multiplier size:     16×16 bits
```

> **要点**：Q8.8 提供良好平衡，范围覆盖典型权重，0.004 的分辨率误差可忽略。但 Q1.7 中，权重超出范围会被裁剪，造成严重误差。**选择正确格式必须了解数据范围。**

---

## 6. 精度与硬件的权衡

数值表示每增加一位，都有真实芯片成本：

```mermaid
graph LR
    subgraph tradeoff["The Design Triangle"]
        PREC["🎯 Precision<br/>(More bits = less error)"]
        AREA["📐 Area<br/>(More bits = bigger chip)"]
        POWER["⚡ Power<br/>(More bits = more energy)"]
    end
    
    PREC --- AREA
    AREA --- POWER
    POWER --- PREC
    
    style PREC fill:#2196F3,color:#fff
    style AREA fill:#FF9800,color:#fff
    style POWER fill:#E53935,color:#fff
```

| 精度 | 乘法器面积 | 每次运算能耗 | 典型用途 |
|:----------|:---------------|:----------|:------------|
| FP32（32 位浮点） | ~15,000 µm² | ~5 pJ | 训练 |
| FP16（16 位浮点） | ~4,000 µm² | ~1.5 pJ | 混合精度训练 |
| INT16（16 位定点） | ~2,000 µm² | ~0.5 pJ | 高精度推理 |
| INT8（8 位定点） | ~500 µm² | ~0.1 pJ | 标准推理 |
| INT4（4 位定点） | ~130 µm² | ~0.03 pJ | 激进量化 |

> **幂律关系**：乘法器面积大致按位宽 n 的 **O(n²)** 增长。位宽减半，面积约节省 **4 倍**，同样芯片面积可容纳 4 倍乘法器。

---

## 核心要点

- **IEEE 754 浮点数**提供巨大动态范围，但需要昂贵的指数逻辑、规格化和舍入硬件
- **定点数**在设计时固定小数点位置，消除上述开销，只需整数乘法器和移位
- **推理加速器偏好定点**，因为训练后权重范围已知，无需浮点的动态范围
- **Q 格式**是关键设计选择：位数少损失准确率，位数多浪费芯片
- **量化**将 FP32 权重转为低精度定点数，是部署流水线的首项优化
- 乘法器面积按 **O(n²)** 增长，8 位乘法器比 32 位版本小约 30 倍

---

## 练习题

### 题目 1：选择正确精度

> **背景**：你是 *EdgeVision AI* 的硬件负责人，设计实时手势分类可穿戴摄像头。CNN 有 200 万个权重，分析表明全部位于 [-2.0, +2.0]。
>
> **约束**：
> - 芯片面积预算：4 mm²
> - 每个 Q8.8 乘法器占 2,000 µm²
> - 每个 Q4.4 乘法器占 500 µm²
> - 实时性能至少需要 128 个并行乘法器
> - 剩余面积用于存储和控制逻辑
>
> **任务**：
> - (a) 计算 128 个 Q8.8 和 Q4.4 乘法器的面积。[2]
> - (b) 哪些格式覆盖 [-2.0,+2.0]？数学验证。[2]
> - (c) FP32 准确率 95%，Q4.4 后 89%，Q8.8 后 94.5%，产品要求 ≥93%。推荐什么格式？还剩多少存储面积？[2]

<details>
<summary><b>解答</b></summary>

**(a)** 乘法器面积：
- Q8.8：128 × 2,000 = 256,000 µm² = **0.256 mm²**
- Q4.4：128 × 500 = 64,000 µm² = **0.064 mm²**

**(b)** 范围检查：
- Q8.8：[-128.0,+127.996]，✅ 覆盖且余量很大
- Q4.4：[-8.0,+7.9375]，✅ 覆盖
- 两格式均覆盖要求范围

**(c)** 推荐：
- Q4.4：89% ❌，低于 93%
- Q8.8：94.5% ✅，满足要求
- **推荐 Q8.8**
- 剩余 4.0 − 0.256 = **3.744 mm²**，用于存储与控制
- 以约 0.5 Mbit/mm² 的 SRAM 密度计算，约 1.87 Mbit，即 234 KB，可在片上存储相当一部分模型权重

</details>

### 题目 2：能量预算分析

> **背景**：*BioSense Labs* 开发癫痫检测神经植入物。模型 500K 参数，每秒推理 200 次，电池提供持续 10 mW。
>
> **已知**：
> - FP32 MAC：5 pJ/次
> - INT8 MAC：0.1 pJ/次
> - 每次推理 2M MAC
> - SRAM 每次 32 位读取：50 pJ
> - 每 MAC 需 2 次读取（权重与激活各一）
>
> **任务**：
> - (a) 计算 FP32、INT8 每次推理的纯计算能耗。[2]
> - (b) INT8 每次读 8 位而非 32 位，对存储能耗有何影响？[1.5]
> - (c) 包括存储能耗，INT8 能否在每秒 200 次时满足 10 mW？展示计算。[2.5]

<details>
<summary><b>解答</b></summary>

**(a)** 每次推理计算能耗：
- FP32：2M × 5 pJ = **10 µJ**
- INT8：2M × 0.1 pJ = **0.2 µJ**
- 仅计算，INT8 **能效高 50 倍**

**(b)** 存储影响：
- FP32：每读 32 位，50 pJ
- INT8：8 位为原来的 1/4，50/4 = **每读 12.5 pJ**，假设能耗随位宽线性变化
- 每推理存储能耗：2M × 2 × 12.5 pJ = **50 µJ**
- 注意，存储能耗仍占主导，这是关键认识

**(c)** INT8 总功率：
- 计算：0.2 µJ × 200 Hz = 40 µW
- 存储：50 µJ × 200 Hz = 10,000 µW = **10 mW**
- 总计约 **10.04 mW**
- **略超预算** ❌。即使用 INT8，**存储访问仍主导能量预算**。应通过后续章节的数据复用减少访问。

</details>

### 题目 3：约束下的格式选择

> **背景**：*AudioNet Inc.* 在微控制器部署关键词检测模型，激活范围 [-1.0,+1.0]，权重范围 [-0.5,+0.5]。MCU 有 8 位定点乘法器。
>
> **任务**：
> - (a) 为权重选择 8 位内精度最高的 Q 格式，分辨率多少？[2]
> - (b) Q1.7（1 符号位、7 小数位）覆盖权重范围吗？最大正数多少？[1]
> - (c) 工程师建议 Q3.5，理由是“更多整数位更安全”。计算分辨率，这个建议合理吗？[2]

<details>
<summary><b>解答</b></summary>

**(a)** 对 [-0.5,+0.5] 权重：
- 用最少整数位覆盖范围
- 尽量增加小数位以提高精度
- 最大绝对值 0.5，至少需 1 个整数位（符号）
- **最佳 Q1.7**：1 符号/整数位 + 7 小数位 = 8 位
- 分辨率 1/2⁷ = **1/128 ≈ 0.0078**

**(b)** Q1.7：
- 最大正数 (2⁷−1)/2⁷ = 127/128 = **0.992**
- 范围 [-1.0,+0.992]
- ✅ 覆盖 [-0.5,+0.5] 且有余量

**(c)** Q3.5：
- 分辨率 1/2⁵ = **0.03125**
- 范围 [-4.0,+3.96875]
- 远超权重所需范围
- **建议不佳**：浪费 2 位在不必要的整数范围，分辨率从 0.008 降至 0.031，**精度降低 4 倍**。权重不会超过 0.5，额外整数位完全浪费。

</details>

---

译注：原文 Q 格式表是粗略范围，精确二补码范围为 $[-2^{m-1},2^{m-1}-2^{-n}]$。0.025 的标准最近舍入 FP32 位串末尾应为 `10011001100110011001101`，原文展示截断值。其预期输出与随机种子生成的数据不完全一致，保留以供对照。面积、能耗和收益取决于实现；定点运算仍可能需要舍入与饱和逻辑。O(n²) 下 32 位与 8 位的面积比应为约 16，原文约 30 倍的说法并非由此公式直接推出。

[← 返回模块 3](README.zh-CN.md) | [下一章：MAC 单元 →](02_mac_operations.zh-CN.md)

[English](01_number_representations.md)
