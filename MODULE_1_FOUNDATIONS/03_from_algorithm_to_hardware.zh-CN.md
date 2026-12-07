# 从算法到硬件：你的第一个机器学习加速器

> **学习目标**
> - 理解训练好的机器学习模型如何变为硬件电路
> - 使用比较器和逻辑门为决策树分类器设计硬件
> - 使用距离计算单元为 K-Means 聚类设计硬件
> - 认识训练硬件与推理硬件的区别
> - 掌握基本硬件概念：寄存器、比较器、触发器和 FP32

---

## 1. 关键认识：硬件中的训练与推理

| 阶段 | 发生什么 | 主要硬件 | 性能目标 |
|:---|:---|:---|:---|
| **训练** | 从数据学习模型权重 | **高算力（GPU/TPU 集群）** | 最大化**吞吐量**（样本/秒） |
| **推理** | 将模型应用于新数据 | **部署平台（边缘/FPGA/ASIC）** | 最小化**延迟**（每次查询毫秒数） |

**两者的硬件需求有根本差异。**训练要求强大的浮点精度和极大的存储带宽，以处理数万亿个数据点。推理要求高效率、低功耗和确定性的速度，以便在真实世界即时响应，例如自动驾驶汽车检测行人。

本课程主要关注**推理加速**：使用预训练模型，构建能以极高速度运行它的定制芯片。

```mermaid
flowchart LR
    subgraph DataCenter["🏢 Training Phase (Cloud)"]
        D["📦 Big Data"] --> T["🔥 Training Accelerator<br/>(GPU / TPU Cluster)"]
        T --> M["📋 Trained Model<br/>(Fixed Weights)"]
    end
    
    subgraph Edge["⚡ Inference Phase (Edge/Device)"]
        M --> H["🔧 Custom Accelerator<br/>(NPU / FPGA / ASIC)"]
        H --> I["🚀 Instant Result<br/>(< 1μs Latency)"]
    end
    
    style D fill:#4CAF50,color:#fff
    style M fill:#FF9800,color:#fff
    style I fill:#2196F3,color:#fff
    style T fill:#F44336,color:#fff
```

> **类比**：训练像编写食谱，缓慢、反复、富有创造性；推理像照着食谱做饭，快速、重复、可优化。我们建造针对食谱优化的专用厨房（硬件），而非针对写食谱过程优化。

---

## 2. 决策树：从软件到芯片

### 2.1 算法

决策树通过一系列按树形组织的比较对数据分类。每个节点将某项特征与阈值比较，结果决定数据沿真分支或假分支继续，直到到达给出最终分类的叶节点。

**例子：“今天应该打网球吗？”**

四项天气特征决定结果：
- **天气状况**：晴、阴、雨
- **温度**：热、温和、凉
- **湿度**：高、正常
- **风力**：弱、强

在历史数据上训练后，算法发现：

```mermaid
graph TD
    R["🌤️ Outlook?"]
    R -->|Sunny| H["💧 Humidity?"]
    R -->|Overcast| Y1["✅ Yes"]
    R -->|Rain| W["💨 Wind?"]
    
    H -->|High| N1["❌ No"]
    H -->|Normal| Y2["✅ Yes"]
    
    W -->|Weak| Y3["✅ Yes"]
    W -->|Strong| N2["❌ No"]
    
    style R fill:#FF9800,color:#fff
    style Y1 fill:#4CAF50,color:#fff
    style Y2 fill:#4CAF50,color:#fff
    style Y3 fill:#4CAF50,color:#fff
    style N1 fill:#F44336,color:#fff
    style N2 fill:#F44336,color:#fff
```

**关键观察**：
- **天气 = 阴** → 始终为**是**，与其他特征无关（温度、湿度、风力成为“不关心项”）
- **天气 = 晴** → 取决于**湿度**，而非风力或温度
- **天气 = 雨** → 取决于**风力**，而非湿度或温度
- **温度**从未出现在树中，没有显著的信息增益

### 2.2 为什么天气状况是根节点：信息增益

训练算法如何决定根节点使用哪项特征？它使用源自熵理论的**信息增益**。

**熵**衡量数据集的不确定性：

```
H(S) = -Σ pᵢ · log₂(pᵢ)
```

网球数据集有 14 个样本（9 个“是”、5 个“否”）：

```
H(S) = -(9/14)·log₂(9/14) - (5/14)·log₂(5/14) ≈ 0.940
```

**信息增益**是根据某一特征划分数据后，熵的减少量：

```
Gain(S, A) = H(S) - Σ (|Sv|/|S|) · H(Sv)
```

计算所有特征的增益后：

| 特征 | 信息增益 | 是否选用？ |
|:---|:---|:---|
| 天气状况 | **0.246** | ✅ 根节点 |
| 湿度 | 0.151 | 在“晴”之后 |
| 风力 | 0.048 | 在“雨”之后 |
| 温度 | 0.029 | ❌ 无用 |

> **增益最高的特征成为根节点。**每次划分后，递归计算剩余特征的增益，确定下一次比较。

### 2.3 将树表示为函数

训练完成后，整个决策树可以写成一个简单函数：

```python
def classify_tennis(outlook, temperature, humidity, wind):
    """
    Decision tree inference — the 'function' learned during training.
    This is exactly what the hardware will implement.
    """
    if outlook == "overcast":
        return "Yes"
    elif outlook == "sunny":
        if humidity == "high":
            return "No"
        else:  # humidity == "normal"
            return "Yes"
    elif outlook == "rain":
        if wind == "weak":
            return "Yes"
        else:  # wind == "strong"
            return "No"

# Test inference
result = classify_tennis("sunny", "hot", "high", "weak")
print(f"Play tennis? {result}")  # Output: No
```

这个函数只是**嵌套的 if-else 比较**，而比较恰好是硬件最擅长的工作。

### 2.4 硬件实现

构建电路时，将每项特征编码为二进制数：

| 特征 | 编码位数 |
|:---|:---|
| 天气状况：晴 = `00`、阴 = `01`、雨 = `10` | 2 位 |
| 湿度：高 = `0`、正常 = `1` | 1 位 |
| 风力：弱 = `0`、强 = `1` | 1 位 |

硬件由检查特征值的**比较器**和组合决策的**逻辑门**（AND、OR、NOT）组成：

```mermaid
flowchart TD
    subgraph Inputs["📥 Input Registers"]
        O["Outlook<br/>(2 bits)"]
        HU["Humidity<br/>(1 bit)"]
        WI["Wind<br/>(1 bit)"]
    end
    
    subgraph Comparators["⚙️ Comparator Bank"]
        C1["Outlook == 01?<br/>(Overcast)"]
        C2["Outlook == 00?<br/>(Sunny)"]
        C3["Outlook == 10?<br/>(Rain)"]
        C4["Humidity == 0?<br/>(High)"]
        C5["Wind == 1?<br/>(Strong)"]
    end
    
    subgraph Logic["🔌 Logic Gates"]
        AND1["AND: Sunny ∧ High"]
        AND2["AND: Rain ∧ Strong"]
        OR1["OR: Combine<br/>all 'No' paths"]
    end
    
    subgraph Output["📤 Result"]
        RES["Classification<br/>(Yes / No)"]
    end
    
    O --> C1 & C2 & C3
    HU --> C4
    WI --> C5
    C2 --> AND1
    C4 --> AND1
    C3 --> AND2
    C5 --> AND2
    AND1 --> OR1
    AND2 --> OR1
    C1 --> RES
    OR1 --> RES
    
    style RES fill:#4CAF50,color:#fff
```

分类的**布尔方程**：

```
YES = Overcast OR (Sunny AND NOT High_Humidity) OR (Rain AND NOT Strong_Wind)
NO  = (Sunny AND High_Humidity) OR (Rain AND Strong_Wind)
```

在硬件中，每个布尔项直接映射为逻辑门：
- `AND` 门 → 条件的交集
- `OR` 门 → 路径的并集
- `NOT` 门（反相器）→ 条件取反

### 2.5 使用的硬件组件

| 组件 | 用途 | 表示 |
|:---|:---|:---|
| **寄存器** | 存储输入特征值 | 32 个触发器连接在一起 |
| **触发器** | 存储 1 位数据 | 基本存储元件 |
| **比较器** | 检查寄存器值是否等于阈值 | `A == B?` → 1 或 0 |
| **与门** | 仅当所有输入均为 1 时返回 1 | 组合条件 |
| **或门** | 任意输入为 1 时返回 1 | 合并分类路径 |
| **反相器（非门）** | 翻转 0↔1 | 表示“假”分支 |

### 2.6 关键路径与延迟

**关键路径**是从输入到输出的最长运算链。对于这棵树：

```
Input Register → Comparator → AND gate → OR gate → Output
     1 cycle       1 cycle      1 cycle     1 cycle
     
Total: ~4 clock cycles
```

时钟为 1 GHz 时，**每次推理 4 ns**，比软件快多个数量级！

> **关键硬件认识**：树越深，关键路径越长，延迟越高。因此训练算法会尝试产生**平衡且浅的树**，这直接影响硬件性能。

---

## 3. 扩展：硬件中的随机森林

单棵决策树对复杂问题可能不够准确。**随机森林**组合多棵树并进行**多数投票**：

```mermaid
flowchart LR
    X["📥 Input<br/>Features"] --> T1["🌲 Tree 1<br/>→ Yes"]
    X --> T2["🌲 Tree 2<br/>→ Yes"]
    X --> T3["🌲 Tree 3<br/>→ No"]
    X --> T4["🌲 Tree 4<br/>→ Yes"]
    X --> T5["🌲 Tree 5<br/>→ No"]
    
    T1 & T2 & T3 & T4 & T5 --> V["🗳️ Majority<br/>Voter"]
    V --> R["✅ Final: Yes<br/>(3 out of 5)"]
    
    style X fill:#FF9800,color:#fff
    style V fill:#9C27B0,color:#fff
    style R fill:#4CAF50,color:#fff
```

在 FPGA 硬件中：
- 每棵树实现为独立的比较器网络
- 所有树**并行**运行，不增加树计算本身的延迟
- 一个简单计数器统计“是”票数
- 最后一个比较器检查 `Yes_count > N/2`

> **实际应用**：高频交易（HFT）公司在 FPGA 上实现决策树与随机森林，以**纳秒级**速度分类股票信号，远快于 CPU 或 GPU 方案。

---

## 4. K-Means 聚类：硬件中的无监督学习

### 4.1 算法

K-Means 根据数据点与簇中心（质心）的**距离**，将其分入 `K` 个簇：

```mermaid
flowchart TD
    S["Start: Choose K<br/>random centroids"] --> A["Assign each point<br/>to nearest centroid"]
    A --> U["Update centroids<br/>(average of members)"]
    U --> C{"Centroids<br/>changed?"}
    C -->|Yes| A
    C -->|No| D["Done! K clusters<br/>identified"]
    
    style S fill:#FF9800,color:#fff
    style D fill:#4CAF50,color:#fff
```

**步骤**：
1. **初始化**：在特征空间中随机放置 K 个质心
2. **分配**：计算每个数据点到全部 K 个质心的距离，将其分配给最近质心
3. **更新**：用分配到各簇的全部点的平均值重新计算质心
4. **重复**：重复步骤 2～3，直至质心稳定（收敛）

### 4.2 关键运算：距离计算

K-Means 中计算开销最大的操作是距离计算。对于两点 `a = (a₁, a₂, ..., aₙ)` 和 `b = (b₁, b₂, ..., bₙ)`：

**欧氏距离**：
```
d(a, b) = √(Σ (aᵢ - bᵢ)²)
```

硬件中通常省去平方根，因为它不会改变哪个质心最近：

```
d²(a, b) = Σ (aᵢ - bᵢ)²
```

### 4.3 K-Means 推理的硬件架构

推理时只需执行**分配**步骤：计算新数据点到所有 K 个质心的距离，选取最小值：

```mermaid
flowchart LR
    subgraph Input["📥 New Data Point"]
        X["x = (x₁, x₂, ..., xₙ)"]
    end
    
    subgraph DistUnits["⚙️ Distance Units (Parallel)"]
        D1["d₁² = Σ(xᵢ - c₁ᵢ)²"]
        D2["d₂² = Σ(xᵢ - c₂ᵢ)²"]
        D3["d₃² = Σ(xᵢ - c₃ᵢ)²"]
        DK["dₖ² = Σ(xᵢ - cₖᵢ)²"]
    end
    
    subgraph MinFinder["🔍 Minimum Finder"]
        MIN["arg min(d₁², d₂², ..., dₖ²)"]
    end
    
    X --> D1 & D2 & D3 & DK
    D1 & D2 & D3 & DK --> MIN
    MIN --> R["📤 Cluster ID"]
    
    style X fill:#FF9800,color:#fff
    style MIN fill:#9C27B0,color:#fff
    style R fill:#4CAF50,color:#fff
```

**硬件基本构件**：
- **减法器**：计算各维度的 `(xᵢ - cᵢ)`
- **乘法器**：对每个差值求平方 `(xᵢ - cᵢ)²`
- **加法树**：累加全部差值平方
- **比较器链**：从 K 个候选中找到最小距离

### 4.4 硬件成本分析

对于 K 个簇、N 维数据：

| 组件 | 数量 | 操作 |
|:---|:---|:---|
| 减法器 | K × N | 每簇每维一个 |
| 乘法器 | K × N | 对每个差值求平方 |
| 加法器 | K × (N-1) | 累加每簇的差值平方 |
| 比较器 | K-1 | 寻找最小距离 |

**例子**：K=4 个簇，N=10 项特征：
- 40 个减法器、40 个乘法器、36 个加法器、3 个比较器
- 合计 119 个算术单元

如果每个单元耗时 1 个时钟周期，并对计算进行流水化：
- 延迟：约 3 个周期（减法 → 乘法 → 加法）
- 吞吐量：流水线填满后每周期完成一次分类

---

## 5. 数值表示：FP32 标准

当特征具有小数值（如温度 100.7°）时，需要标准化的硬件表示方式。**IEEE 754 FP32**（32 位浮点数）格式是通用方案：

```
| Sign (1 bit) | Exponent (8 bits) | Mantissa (23 bits) |
|     0/1      |     biased exp.   |    fractional part  |
```

**例子**：用 FP32 表示 100.7：
1. 转成二进制：100.7₁₀ = 1100100.1011...₂
2. 规格化：1.1001001011... × 2⁶
3. 编码：
   - 符号位：0（正数）
   - 指数：6 + 127（偏置）= 133 = 10000101₂
   - 尾数：10010010110011...（23 位）

```python
import struct

def float_to_binary32(value):
    """Show how a decimal number is stored in FP32 format."""
    packed = struct.pack('!f', value)
    binary = ''.join(f'{byte:08b}' for byte in packed)
    
    sign = binary[0]
    exponent = binary[1:9]
    mantissa = binary[9:32]
    
    print(f"Value: {value}")
    print(f"Sign:     {sign} ({'positive' if sign == '0' else 'negative'})")
    print(f"Exponent: {exponent} (biased: {int(exponent, 2)}, actual: {int(exponent, 2) - 127})")
    print(f"Mantissa: {mantissa}")
    print(f"Full:     {binary}")

float_to_binary32(100.7)
# Sign:     0 (positive)
# Exponent: 10000101 (biased: 133, actual: 6)
# Mantissa: 10010010110011001100110
```

> **硬件影响**：FP32 比较器和乘法器在面积与功耗方面都明显比整数版本昂贵。因此许多 AI 加速器使用 FP16、INT8 甚至 INT4 等**低精度**格式；优化模块将深入讨论。

---

## 6. 串联全流程：设计流程

```mermaid
flowchart TD
    A["1️⃣ Choose Algorithm<br/>(Decision Tree, K-Means, CNN...)"] --> B["2️⃣ Train in Software<br/>(Python, scikit-learn, PyTorch)"]
    B --> C["3️⃣ Extract Parameters<br/>(Thresholds, weights, centroids)"]
    C --> D["4️⃣ Design Circuit<br/>(Comparators, ALUs, memory)"]
    D --> E["5️⃣ Implement on FPGA<br/>(RTL → Synthesis → Bitstream)"]
    E --> F["6️⃣ Optionally Tape-out ASIC<br/>(For mass production)"]
    
    style A fill:#FF9800,color:#fff
    style C fill:#FF5722,color:#fff
    style F fill:#9C27B0,color:#fff
```

**黄金法则**：软件训练阶段提供固定且已知的模型，硬件设计阶段尽可能高效地实现同一个模型。

---

## 核心要点

- **硬件加速器实现推理**而非训练，模型已在软件中训练好
- **决策树**映射为比较器与 AND/OR/NOT 门，每个树节点变为一个硬件比较器
- **随机森林**并行复制这种结构，并增加多数投票器
- **K-Means**映射为减法器、乘法器、加法树与最小值查找器
- **关键路径**（最长运算链）决定推理延迟
- **FP32**是硬件表示小数的标准，但成本高，因此需要降低精度

---

## 练习题

### 题目 1：决策树硬件设计

> **背景**：*TradeBot Systems* 已训练一个股票分类决策树，结构如下：
>
> ```
> 根节点：Price_Change > 2.5%？
> ├── 真：Volume > 1M？
> │   ├── 真：→ BUY（买入）
> │   └── 假：Momentum > 0.7？
> │       ├── 真：→ BUY（买入）
> │       └── 假：→ HOLD（持有）
> └── 假：Price_Change < -2.5%？
>     ├── 真：→ SELL（卖出）
>     └── 假：→ HOLD（持有）
> ```
>
> **任务**：
> - (a) 写出 BUY、SELL 和 HOLD 的布尔方程。[3]
> - (b) 硬件实现需要多少个比较器？[1]
> - (c) 关键路径深度是多少个比较器级？2 GHz 下推理延迟是多少？[1.5]

<details>
<summary><b>解答</b></summary>

**(a)** 布尔方程（采用缩写）：

```
Let P+ = (Price_Change > 2.5%)
Let P- = (Price_Change < -2.5%)
Let V  = (Volume > 1M)
Let M  = (Momentum > 0.7)

BUY  = P+ AND V
     OR P+ AND (NOT V) AND M

SELL = (NOT P+) AND P-

HOLD = P+ AND (NOT V) AND (NOT M)
     OR (NOT P+) AND (NOT P-)
```

**(b)** 所需比较器：
- `Price_Change > 2.5%` → 1 个
- `Volume > 1M` → 1 个
- `Momentum > 0.7` → 1 个
- `Price_Change < -2.5%` → 1 个
- **合计：4 个比较器**

**(c)** 关键路径：
- 最长路径为 `Price_Change > 2.5%` → `Volume > 1M` → `Momentum > 0.7` → 与门 → 或门
- **深度：3 个比较器级 + 2 个逻辑级 = 5 级**
- 2 GHz 时每周期 0.5 ns：**每次推理 5 × 0.5 ns = 2.5 ns**

对于高频交易，2.5 ns 极具竞争力，比 CPU 实现快多个数量级。

</details>

### 题目 2：K-Means 硬件规模估算

> **背景**：*MedCluster AI* 需要用 8 项生理特征（心率、血压、体温等）把患者生命体征分为 K=5 个风险类别。每项特征采用 FP32 格式。
>
> **任务**：
> - (a) 计算所需算术单元（减法器、乘法器、加法器）总数。[2]
> - (b) 存储全部质心坐标需要多少字节片上存储？[1]
> - (c) 如果每个算术单元需要 500 个 FPGA LUT，目标 FPGA 有 100,000 个 LUT，设计能否放下？占用率多少？[2]

<details>
<summary><b>解答</b></summary>

**(a)** 算术单元：
- 减法器：K × N = 5 × 8 = **40 个**
- 乘法器：K × N = 5 × 8 = **40 个**（求平方）
- 加法器：K × (N-1) = 5 × 7 = **35 个**（各簇求和）
- 比较器：K-1 = **4 个**（求最小值）
- **合计：119 个算术单元**

**(b)** 质心存储：
- 每个质心：8 项特征 × 4 字节（FP32）= 32 字节
- 总计：5 个质心 × 32 字节 = **160 字节**
- 可轻松放入片上寄存器，无需外部存储！

**(c)** FPGA 占用率：
- 所需 LUT 总数：119 个单元 × 500 LUT = **59,500 LUT**
- 可用：100,000 LUT
- 占用率：59,500 ÷ 100,000 = **59.5%**
- **可以放下**，剩余 40.5% 可供控制逻辑、I/O 及未来增加簇或特征。

</details>

### 题目 3：精度权衡分析

> **背景**：你正在设计 K-Means 加速器，考虑全部计算使用 INT8（8 位整数）替代 FP32（32 位浮点数）。
>
> **已知**：
> - FP32 乘法器：500 LUT、5 ns 延迟
> - INT8 乘法器：50 LUT、1 ns 延迟
> - 设计需要 40 个乘法器
>
> **任务**：
> - (a) 比较 FP32 与 INT8 设计的总 LUT 用量和延迟。[2]
> - (b) INT8 有什么潜在准确率风险？给出一个可能误分类的具体场景。[2]
> - (c) 提出兼顾准确率与效率的混合方案。[1]

<details>
<summary><b>解答</b></summary>

**(a)** 对比：

| 指标 | FP32 设计 | INT8 设计 | 改善 |
|:---|:---|:---|:---|
| LUT 用量 | 40 × 500 = 20,000 | 40 × 50 = 2,000 | **缩小 10 倍** |
| 延迟 | 5 ns | 1 ns | **加快 5 倍** |

**(b)** INT8 准确率风险：
- INT8 表示 -128～+127（无符号为 0～255）
- 两质心非常接近时，例如 A 为 45.3、B 为 45.7，原文假设 INT8 将二者均取整为 45，使其**无法区分**
- 45.5 处的数据点在 INT8 下与两个质心等距，导致任意分配
- 医疗应用中尤其危险，因为生命体征的细微差异可能区分“正常”与“有风险”

**(c)** 混合方案：
- **减法与平方使用 INT8**，这些运算适合降低精度
- **累加使用 INT16 或 INT32**，对差值平方求和，避免溢出
- 这称为**混合精度**设计，可获得 INT8 面积/速度收益的 80%，同时保留 FP32 的大部分精度

</details>

---

译注：本章保留原文简化模型。组合逻辑的传播延迟并不天然等于一个时钟周期；比较器可并行计算，关键路径取决于电路与寄存器划分。K-Means 的加法树及最小值选择也有延迟，不能普遍保证总计 3 周期。45.3 与 45.7 均变为 45 对应截断假设，通常四舍五入并非如此；INT8 减法、平方所需位宽和混合精度收益应根据实际范围与实验确定。

[English](03_from_algorithm_to_hardware.md)
