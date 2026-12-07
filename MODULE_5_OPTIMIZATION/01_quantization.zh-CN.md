# 量化：从 FP32 到 INT8 及更低精度

> **学习目标**
> - 理解 FP32 浮点与 INT8 整数硬件的巨大差异
> - 应用仿射量化数学变换 $r=S(q-Z)$
> - 区分训练后量化（PTQ）与量化感知训练（QAT）
> - 探索 INT4、INT2 等低于字节精度的发展

---

## 1. 为什么量化？硬件现实

模块 3 介绍了复杂的 IEEE 754 FP32 乘法器：提取尾数、相乘、指数相加、规格化结果。

纯整数乘法器（如 INT8 MAC）只需标准与门和全加器网格。

**以约 45nm CMOS 成本为例：**

| 操作 | 位宽 | 相对能耗 | 相对芯片面积 |
|:----------|:----------|:----------------|:----------------------|
| **浮点加法** | 32 位 | 30× | 30× |
| **浮点乘法** | 32 位 | 100× | 100× |
| **整数加法** | 8 位 | 1× | 1× |
| **整数乘法** | 8 位 | 5× | 5× |

存储带宽也直接受数据大小影响。总线上传 FP32 相比 INT8 需要 **4 倍能量和时间**。FP32 转 INT8 可立刻减少 75% 存储负担与 90% 以上计算面积。

代价是小数精度损失。**量化**就是尽量少损失准确率地把精度压缩为整数的数学方法。

```mermaid
graph LR
    subgraph Range ["Floating Point (Smooth)"]
        R1[-2.0] --- R2[-1.0] --- R3[0.0] --- R4[1.0] --- R5[2.0]
    end
    
    Range -->|Quantize| Steps
    
    subgraph Steps ["INT8 (Chunky)"]
        Q1[0] --- Q2[64] --- Q3[128] --- Q4[192] --- Q5[255]
    end
    
    style Steps fill:#f9f,stroke:#333,stroke-width:2px
```

> **类比**：用乐高搭建平滑圆润的山。大量小积木（FP32）可逼真还原，只有 256 个大积木（INT8）时变为阶梯。量化目标是合理安排这 256 级，使阶梯仍反映山峰形状。

---

## 2. 仿射量化公式

从实浮点值 r 映射到整数 q 的标准方法是**仿射量化**，即带偏移的线性映射。

实值 FP32 与量化 INT8 的关系：

$$r=S\times(q-Z)$$

其中：
- **r**：FP32 实值。
- **q**：量化整数，如无符号 [0,255] 或有符号 [-128,127]。
- **S（缩放因子）**：正 FP32 数，规定整数间的实值步长。
- **Z（零点）**：整数，规定真实 0.0 在量化空间对应哪个值。

### 2.1 计算 S 与 Z

先观察张量实值最小值、最大值，范围为 $[r_{min},r_{max}]$。

假设映射为 8 位无符号整数，$q_{min}=0,q_{max}=255$。

1. **计算缩放因子/步长：**
   $$S=\frac{r_{max}-r_{min}}{q_{max}-q_{min}}$$
2. **计算零点：**希望 0.0 尽可能精确映射到整数零点，因为填充与 ReLU 依赖精确零。
   $$Z=\text{round}\left(q_{min}-\frac{r_{min}}{S}\right)$$

*Z 若超出 [0,255]，则裁剪到端点。*

### 计算示例

权重范围 -2.0 至 4.0，量化到 `[0,255]`：

1. $S=(4-(-2))/255=6/255\approx0.0235$
2. $Z=\text{round}(0-(-2)/0.0235)=\text{round}(85.1)=85$

所以实值 0.0 表示为整数 85。
实值 4.0 表示为 $q=\text{round}(4/0.0235)+85=170+85=255$。

---

## 3. PTQ 与 QAT

将平滑数值压缩为 256 个离散台阶，必然引入**量化噪声**。主要有两种应对策略。

### 3.1 训练后量化（PTQ）

先在 GPU 上正常以 FP32 训练，完全结束后冻结权重。再把“校准数据集”输入网络，观察中间激活范围，计算各自 S 和 Z。

*优点*：快速，无需重新训练。
*缺点*：准确率可能明显下降，例如 Top-1 从 78.1% 降至 76.5%。

### 3.2 量化感知训练（QAT）

PTQ 损失过大时使用 QAT。在 FP32 训练后期注入模拟 INT8 截断与舍入效果的节点，网络“知道”最终会量化，梯度下降因此调整权重，使其适应离散台阶。

*优点*：可几乎恢复全部 FP32 准确率。
*缺点*：训练计算成本很高。

---

## 4. 低于字节的精度（INT4、INT2）

模型扩展到数十亿参数，如 LLM，INT8 有时仍太重，产业正积极探索**亚字节精度**。

- **INT4（16 个离散值）**：相比 INT8，再减少 50% 带宽和存储。但仅用 16 级表达复杂分布，原文称需要特殊非线性映射，如 Nvidia FP4 或分块浮点格式。
- **INT2/三值 [-1,0,1]**：三值权重无需真正乘法，只需 MUX 选择原值、取负或零。
- **二值/1 位 [-1,1]**：以 XNOR 替代 MAC，这类网络称二值神经网络 BNN。

INT4 虽大幅减少存储，但从 8 位总线紧密打包的数据中提取并计算 4 位数，需要专门解包逻辑。

---

## 5. 例题：量化权重张量

将 2×2 权重矩阵从 FP32 量化为无符号 INT8。

**权重：**
$$W=\begin{bmatrix}-1.2&0.5\\2.8&3.5\end{bmatrix}$$

**步骤 1：范围**
- $r_{min}=-1.2,r_{max}=3.5$
- $q_{min}=0,q_{max}=255$

**步骤 2：缩放 S**
- $S=(3.5-(-1.2))/255=4.7/255\approx\mathbf{0.01843}$

**步骤 3：零点 Z**
- $Z=\text{round}(0-(-1.2)/0.01843)=\text{round}(65.11)=\mathbf{65}$

**步骤 4：量化，$q=\text{round}(r/S)+Z$**
- $w_{11}:\text{round}(-1.2/0.01843)+65=-65+65=\mathbf0$，最小值映射到整数下限。
- $w_{12}:\text{round}(0.5/0.01843)+65=27+65=\mathbf{92}$。
- $w_{21}:\text{round}(2.8/0.01843)+65=152+65=\mathbf{217}$。
- $w_{22}:\text{round}(3.5/0.01843)+65=190+65=\mathbf{255}$，最大值映射到上限。

**得到的 INT8 矩阵：**
$$W_{int8}=\begin{bmatrix}0&92\\217&255\end{bmatrix}\quad(S=0.01843,Z=65)$$

---

### 代码示例：仿射量化

```python
import numpy as np

def quantize_affine(tensor, bits=8):
    """Quantize a floating-point tensor to unsigned integer using affine mapping."""
    q_min, q_max = 0, 2**bits - 1
    r_min, r_max = tensor.min(), tensor.max()
    
    scale = (r_max - r_min) / (q_max - q_min)
    zero_point = int(round(q_min - r_min / scale))
    zero_point = np.clip(zero_point, q_min, q_max)
    
    # Quantize: q = round(r/S) + Z
    q = np.clip(np.round(tensor / scale) + zero_point, q_min, q_max).astype(np.uint8)
    # Dequantize: r_hat = S * (q - Z)
    r_hat = scale * (q.astype(np.float32) - zero_point)
    
    return q, r_hat, scale, zero_point

# Simulate a weight tensor
weights = np.array([-2.0, -0.5, 0.0, 1.3, 4.0], dtype=np.float32)
q, r_hat, S, Z = quantize_affine(weights)

print(f"Scale: {S:.4f}, Zero-Point: {Z}")
print(f"Original:    {weights}")
print(f"Quantized:   {q}")
print(f"Dequantized: {r_hat}")
print(f"Max error:   {np.max(np.abs(weights - r_hat)):.4f}")
# Max error ≈ 0.0118 — less than 0.5% for 8-bit!
```

---

## 核心要点

- 浮点硬件庞大、耗电、占用大量存储带宽。
- **仿射量化**用缩放和零点将实值映射到整数网格。
- 准确设置 Z 很重要，因为填充和 ReLU 后经常出现零。
- **PTQ** 是快速事后转换，**QAT** 通过再训练适应 INT8 离散性。
- INT4、三值等极低精度是边缘 AI 前沿，部分情形能以 MUX 或 XNOR 替代复杂乘法器。

---

## 练习题

### 题目 1：量化激活

> **背景**：编写加速器编译器的量化模块，校准批次经过激活层后观测范围 -1.5 至 6.0。
>
> **任务**：
> - (a) 量化至无符号 8 位 [0,255] 时 S 是多少？[1]
> - (b) Z 是多少？[1]
> - (c) 实值 `3.0` 如何表示？[1]

<details>
<summary><b>解答</b></summary>

**(a) 缩放：**
- 实值跨度 6−(-1.5)=7.5
- 整数跨度 255
- $S=7.5/255\approx\mathbf{0.02941}$

**(b) 零点：**
- $Z=\text{round}(0-(-1.5/0.02941))$
- $Z=\text{round}(51.00)=\mathbf{51}$

**(c) 量化 3.0：**
- $q=\text{round}(r/S)+Z$
- $q=\text{round}(3/0.02941)+51$
- $q=102+51=\mathbf{153}$

</details>

### 题目 2：动态范围与最低有效位

> **背景**：两个模型权重张量，A 范围 [-10,10]，B 范围 [-0.1,0.1]，均量化至有符号 INT8 [-128,127]。
>
> **任务**：
> - (a) 分别计算精度，即最低有效位的值 S。[1]
> - (b) 实值为 0.005 时，哪种相对舍入误差更大？[1]

<details>
<summary><b>解答</b></summary>

**(a) 精度 S：**
- 有符号对称量化使用 $S=\text{Max\_Abs\_Value}/127$。
- A：$S=10/127=\mathbf{0.0787}$。
- B：$S=0.1/127=\mathbf{0.000787}$。

**(b) 舍入误差：**
- 表示 0.005 时：
- **A**：$q=\text{round}(0.005/0.0787)=0$，数值完全丢失，误差 0.005。
- **B**：$q=\text{round}(0.005/0.000787)=6$，保留了数值，误差约 0.00028。
- **结果**：A 的巨大范围使台阶粗糙，无法分辨小数，因此误差更大。

</details>

---

译注：INT4 是整数格式，FP4 是浮点格式，二者不应等同，INT4 也可以线性量化。FP32 本身是有限精度，原文“无限平滑”是类比。四倍能耗/时间及 QAT 完全恢复准确率不是保证。代码未处理常量张量导致 S=0 的情况，且固定转为 uint8，不适用于任意 bits。原文第 1 题缺少折叠闭合标签，中文版已补齐。

[← 返回模块目录](README.zh-CN.md) | [下一章：剪枝与稀疏性 →](02_pruning_and_sparsity.zh-CN.md)

[English](01_quantization.md)
