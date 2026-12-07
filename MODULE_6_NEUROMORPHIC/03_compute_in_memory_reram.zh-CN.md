# 基于 ReRAM 的存内计算

> **学习目标**
> - 定义存内计算（CIM）的物理概念
> - 理解忆阻器/ReRAM 如何作为可调模拟电阻
> - 将矩阵乘法直接映射到欧姆和基尔霍夫定律
> - 评估 ADC、DAC 等阵列外围开销

---

## 1. 摆脱冯·诺依曼瓶颈

存储与 MAC 之间反复传数据耗能巨大。SNN 虽以时间编码，但仍通常需要与 SRAM 分离的加法逻辑。

如果不只是把计算放在存储*旁边*，而让**存储单元本身完成物理计算**呢？

这就是**存内计算（CIM）**。不再取 W、送 ALU、输入 X，而把 X 作为电压直接施加到存储阵列，利用物理定律在结构内计算点积，无需常规数字门阵列逐项乘加。

### 模拟（AIMC）与数字（DIMC）

CIM 的纯模拟形式使用电阻，但有两类路线：
1. **模拟存内计算 AIMC**：用电流、电压物理计算，极高效，但有噪声和昂贵转换器。
2. **数字存内计算 DIMC**：存储位单元内部或近旁共置逻辑门，抗噪声、无需 ADC，但比电阻网格占更多面积。

---

## 2. 忆阻器（ReRAM）

AI 存内计算可使用**忆阻器**，名称来自 Memory+Resistor，通常以**阻变随机存取存储器 ReRAM**实现。

典型 SRAM 用 6 个晶体管保存 1/0，易失，断电丢失。

忆阻器由两电极间薄金属氧化物层构成。施加特定高压编程脉冲，推动氧离子改变材料的**电阻**。物理化学状态改变后，断电仍能保持，属于非易失存储。

### 模拟突触

电阻可编程到多级，如 1000Ω、2000Ω、3000Ω，因此一个 ReRAM 单元可模拟保存网络权重 W。工程师常用电阻倒数**电导 G=1/R**。

高电导表示强连接（大权重），低电导表示弱或剪枝连接（小权重）。

---

## 3. 物理矩阵乘法

权重编程到微型 ReRAM 交叉阵列后，可通过电流、电压直接执行网络层。原文把这种快速并行过程形容为“光速”。

将神经网络数学对应到电学定律：

### 3.1 分解数学

**神经计算，单元素：**
$$\text{输出}=\text{输入}\times\text{权重}$$

**欧姆定律：**
电导 G 两端施加电压 V，电流为：
$$I=V\times G$$

形式完全相同！
- 输入激活编码为**电压**。
- 神经权重编码为**电导**。
- **电流**对应乘法结果。

### 3.2 矩阵与基尔霍夫定律

**神经点积：**
$$\text{总输出}=W_1X_1+W_2X_2+W_3X_3$$

**基尔霍夫电流定律：**
公共节点流出电流等于流入电流总和。
$$I_{total}=I_1+I_2+I_3$$

同时向水平线施加电压，电流经 ReRAM 权重进入垂直线，垂直线物理汇总电流。

```mermaid
flowchart LR
    subgraph Crossbar Array Computation
        direction TB
        V1["V_in 1"] -->|Wire| R1["ReRAM G1"]
        V2["V_in 2"] -->|Wire| R2["ReRAM G2"]
        V3["V_in 3"] -->|Wire| R3["ReRAM G3"]
        
        R1 -->|I_1| SUM
        R2 -->|I_2| SUM
        R3 -->|I_3| SUM
        
        SUM["Vertical Wire physically sums current"] --> I_OUT["I_total<br/>(Dot Product)"]
    end
    
    style R1 fill:#FF9800,color:#fff
    style R2 fill:#FF9800,color:#fff
    style R3 fill:#FF9800,color:#fff
    style I_OUT fill:#4CAF50,color:#fff
```

### 3.3 交叉阵列操作流程

1. **编程**：W 转为电导，写电路用高压脉冲设定每个行列交点单元的电阻。
2. **推理**：
   - DAC 将输入 X 转为模拟电压 $V_j$。
   - 同时施加全部电压到水平行。
   - 各单元电流 $I_{i,j}=V_jG_{i,j}$。
   - 列底电流按基尔霍夫定律等于本列电流总和。
   - $I_{out,i}=\sum_jV_jG_{i,j}$。
3. **转换**：每列底部 ADC 采样电流，转回数字值供下一层。

**CIM 的力量**：数字 TPU 需大量独立逻辑门；模拟交叉阵列只需向可编程电阻网格施加电信号，就能并行完成。存储*就是*乘法器，导线*就是*加法器。

### 代码示例：模拟交叉阵列

```python
import numpy as np

def simulate_crossbar(V_in, G_matrix, noise_sigma=0.01):
    """Simulate physical matrix multiplication in a ReRAM crossbar."""
    # Add physical noise (variability in programming conductance)
    G_noisy = G_matrix + np.random.normal(0, noise_sigma, G_matrix.shape)
    
    # Kirchhoff's Law: I[channel] = sum(V[row] * G[row, channel])
    I_out = np.dot(V_in, G_noisy)
    
    return I_out

# Weights quantized to conductances (0.0 to 1.0 mS)
weights = np.array([[0.5, 0.1], [0.2, 0.8]])
inputs = np.array([0.9, 0.4]) # Input voltages

ideal_result = np.dot(inputs, weights)
analog_result = simulate_crossbar(inputs, weights)

print(f"Ideal Physical Result: {ideal_result}")
print(f"Noisy Analog Result:  {analog_result}")
print(f"Error: {np.abs(ideal_result - analog_result)}")
```

---

## 4. ADC 与 DAC 的开销

其余计算机和软件是数字的，必须先把 INT8 转为电压，再把电流结果转回数字以传给下一层。

### 转换瓶颈

1. **DAC（数模转换器）**：水平行边缘把 8 位数字像素转为指定电压。
2. **ADC（模数转换器）**：垂直列底部读取汇总电流，离散化为数字输出。

**“85/15”问题：**
原文称真实 AIMC 中 **ADC、DAC 常占 80%～90% 面积和功耗**。
- 交叉阵列计算本身近乎“免费”，飞焦级。
- ADC 转换昂贵，皮焦级。
精度从 4 位增至 8 位时，ADC 面积、功耗可能**指数式增加**。因此原文称多数 CIM 偏向 1 位或 4 位低精度。

### SRAM 替代路线

许多研究也使用 **SRAM-CIM**：同时激活多条字线，使位线放电速率与存储比特有关。这样可沿用成熟制造工艺，同时获得存储计算共置优势。

---

## 5. 例题：带噪声的交叉阵列计算

计算模拟交叉阵列的精度影响。

**输入**：V=[0.1,0.8,0.5] V  
**权重电导**：G=[100,200,50] µS

**步骤 1：理想电流**
- $I_1=0.1×100=10\ \mu A$
- $I_2=0.8×200=160\ \mu A$
- $I_3=0.5×50=25\ \mu A$
- **总计 195 µA**。

**步骤 2：器件变化**
若中间 G₂ 编程误差 +10%：
- $G_{2,noisy}=220\ \mu S$
- $I_{2,noisy}=0.8×220=176\ \mu A$
- **总计 10+176+25 = 211 µA**。

**结论**：数字逻辑中 2×2 是 4；模拟 CIM 中可能随温度、器件化学状态变为 4.1 或 3.9，因此模型需要**噪声感知训练**等补偿。

---

## 核心要点

- **CIM** 把存储阵列变为数学计算单元，缓解冯·诺依曼瓶颈。
- **AIMC** 用模拟物理提高密度，**DIMC** 用共置数字逻辑提高抗噪声能力。
- **ReRAM/忆阻器**是非易失单元，以可编程电阻表示权重。
- **欧姆定律 I=VG** 与**基尔霍夫定律**在物理层并行实现点积。
- **ADC、DAC** 是模拟 CIM 的隐藏成本，某些设计可占系统功耗 80% 以上。

---

## 练习题

### 题目 1：欧姆定律与交叉阵列

> **背景**：分析 2×2 模拟 RRAM 阵列，V₁=0.5V、V₂=1.0V，第一输出列电导 G₁₁=20µS、G₂₁=50µS。
>
> **任务**：
> - (a) 输入 1 经单元 (1,1) 贡献多少电流？[1]
> - (b) 输入 2 经单元 (2,1) 贡献多少？[1]
> - (c) 第一列底部 ADC 读取总电流多少？[1]

<details>
<summary><b>解答</b></summary>

**(a)** $I_1=V_1G_{11}=0.5×20=\mathbf{10\ \mu A}$。

**(b)** $I_2=V_2G_{21}=1.0×50=\mathbf{50\ \mu A}$。

**(c)** $I_{total}=I_1+I_2=10+50=\mathbf{60\ \mu A}$。
ADC 需校准，把 60 微安映射为对应神经输出整数。

</details>

### 题目 2：ADC 瓶颈

> **背景**：INT8 模型的 CIM 芯片有两类列 ADC 可选：A 为 4 位，每转换 1 pJ；B 为 8 位，每转换 16 pJ。
>
> **任务**：
> - (a) 8 位训练模型改用 A 节能，准确率会怎样？[1]
> - (b) 128 列、100 MHz，全用 B，ADC 阵列功耗多少？[2]

<details>
<summary><b>解答</b></summary>

**(a)** 精度损失：
- 4 位 ADC 把每层结果压到 $2^4=16$ 级。
- 每步丢信息，原文称可能降至 0% 或近随机，除非使用量化感知训练适应 4 位。

**(b)** 功耗：
- 128×100×10⁶ = 12.8×10⁹ 次转换/秒。
- 功率 = 12.8×10⁹ ×16×10⁻¹² J/s。
- **204.8 mW**。
- **分析**：阵列计算或仅几 mW，ADC 却超过 200 mW，这就是模拟计算的**转换税**。

</details>

---

译注：模拟计算并非无延迟，受 RC、建立时间、噪声和转换速度限制；ReRAM 保持也非永久无限。单个正电导无法直接表示负权重，通常需差分单元等编码。80%～90% 外围占比和低精度限制依赖具体架构。4 位 ADC 造成多少准确率损失必须实测，不能断言降到 0%。代码噪声模型仅为教学模拟。第 1 题缺失的折叠闭合已补齐。

[← 上一章：SNN](02_spiking_neural_networks.zh-CN.md) | [下一模块：Transformer 与 LLM →](../MODULE_7_TRANSFORMERS_LLM/README.zh-CN.md)

[English](03_compute_in_memory_reram.md)
