# 数据流分类

> **学习目标**
> - 定义硬件加速器语境下的“数据流”
> - 比较权重驻留（WS）、输出驻留（OS）、行驻留（RS）架构
> - 理解不同存储层次的能耗等级
> - 根据硬件拓扑决定哪些数据最适合映射到本地寄存器

---

## 1. 什么是数据流？

处理器的**控制流**决定接下来执行什么指令，如循环、条件分支。固定网格逻辑加速器的控制流很简单，更重要的是**数据流**。

**数据流**描述数据如何在大量 PE 和存储体之间路由，定义：
1. PE 寄存器内固定什么？
2. 什么水平移动？
3. 什么垂直移动？

神经网络 MAC 卷积阵列涉及三类数据：
1. **权重 W**：模型参数。
2. **输入/激活 I**：输入像素或特征图。
3. **部分和/输出 O**：最终形成输出特征图的运行中累计值。

“驻留”数据流指出，在一块数据计算期间，哪类数据固定于某个 PE 的本地寄存器。保持数据不动可减少全局 SRAM 读写，节省大量能量。

---

## 2. 能耗层次

读取数据所需能量随存储距离增加而明显增大，这解释了数据流的重要性。

45nm CMOS 下，相对一次 MAC 的大致能耗：

| 操作 | 相对能耗 |
|:----------|:---------------------|
| 一次 MAC | 1× |
| PE 内寄存器读取 | ~1～2× |
| 相邻 PE 路由 | ~2× |
| 片上全局 SRAM 缓冲 | ~50× |
| 片外 DRAM 读取 | **~1000～3000×** |

**任何数据流的目标**：尽可能多地访问本地 PE 寄存器（1×），尽可能少地访问片外 DRAM（3000×）。

### 隐藏成本：连线

现代 10nm 以下芯片中，原文强调功耗最大的不是晶体管，而是**连线**。在 1 mm 长连线上搬运数据的能量可超过上百次 MAC。
1. **多播**：同一值同时发往一行所有 PE。连线昂贵，但复用高。
2. **单播**：相邻 PE 逐个传送。连线短、能量低，但延迟高。
数据流决定芯片支付哪类“隐藏连线成本”。

---

## 3. 权重驻留（WS）

**权重驻留**架构从 SRAM 取出滤波器权重，加载到 PE 本地寄存器。锁定后，直到换新权重块才移动。

- **驻留**：权重 W
- **移动**：输入 I 沿行广播，部分和 O 沿列向下流动

```mermaid
flowchart TD
    subgraph WS ["Weight Stationary PE"]
        direction TB
        I["Input (Flows across)"] --> PE
        PW["Weight (Locked inside)"] -.-> PE
        P["Partial Sum (Flows down)"] --> PE
        
        PE["MAC<br/>+"] --> P_out["To next PE (down)"]
    end
    
    style PE fill:#FF9800,color:#fff
    style PW fill:#4CAF50,color:#fff
```

**优点：**
- 适合权重大量复用，如卷积和大批量 FC。
- **Google TPU v1** 和 **NVDLA** 采用这一方法。

**缺点：**
- 大量部分和在芯片内移动，路由功耗高，需大型阵列外累加器。

---

## 4. 输出驻留（OS）

**输出驻留**架构中部分和不移动。给 PE 分配具体输出坐标 `O(x,y)`，在本地寄存器累加 MAC 结果。

- **驻留**：部分和/输出 O
- **移动**：输入 I 与权重 W 流过阵列，常同时广播

```mermaid
flowchart TD
    subgraph OS ["Output Stationary PE"]
        direction TB
        I["Input (Flows across)"] --> PE
        W["Weight (Flows down)"] --> PE
        
        PO["Output / Partial Sum<br/>(Locked inside)"] -.-> PE
        
        PE["MAC<br/>+"] -.-> PO
    end
    
    style PE fill:#2196F3,color:#fff
    style PO fill:#4CAF50,color:#fff
```

**优点：**
- 部分和精度更高，如 32 位整数相对于 8 位输入，搬运需更多线；固定它可减少高带宽内部路由。
- 自然减少大型阵列外累加器需求。
- **ShiDianNao** 和部分边缘计算设计采用。

**缺点：**
- 权重与输入都需持续广播，SRAM 读取能耗高。

---

## 5. 行驻留（RS）

**行驻留**由 MIT **Eyeriss** 项目开创。它不是完全固定单一数据类型，而把卷积的*一维行*映射到 PE 的*一维行*。

### 一维映射逻辑

这种布局利用二维卷积特有的滑动窗口性质。
1. **垂直映射**：权重滤波器各行分配给不同 PE 行。
2. **水平滑动**：输入激活行水平流过 PE 行，与驻留权重行交互。
3. **对角传递**：多个输入行共同贡献一个输出行，部分和沿对角/垂直方向传送，在正确时刻求和。

这样同时最大化三类数据的**局部空间复用**，多数数据局限于一行或一列。

**类比：**想象三个杂耍者。
- **WS** 中一人固定持球（权重），其他人把球从他身旁抛过。
- **OS** 中一人接球并放进口袋（部分和）。
- **RS** 中所有人完美同步地围成小圈抛接，球无需离开小圈送到远处箱子（DRAM）。

**优点：**
- 均衡三类数据搬运，实现 CNN 很高的总体能效。
- 中间数据在网格内停留更久，延后使用全局缓冲。

**缺点：**
- PE 硬件与控制逻辑极复杂，需专门状态机和多级本地缓冲管理滑动窗口。

---

## 6. 例题：比较数据搬运

考虑 3×3 滤波器和 5×5 输入块的卷积。

### 情境 A：权重驻留
- 9 权重加载至 3×3 网格。
- **成本**：一次性 9 次 SRAM 读取。
- 每个输入像素从 SRAM 读取并广播，共 25 次。
- 每个部分和向下移动，3×3 输出约需 9×3 = 27 次移动。

### 情境 B：输出驻留
- 9 个输出部分和固定在 3×3 网格。
- **成本**：最终输出前，部分和移动 0 次。
- 每个权重逐拍流过，9 权重乘以复用次数。
- 每个输入也逐拍流过。

### 情境 C：行驻留（Eyeriss）
- 第一 PE 行保存 3 个权重。
- 第二 PE 行也保存一行 3 个权重。
- 输入行流过第一行后，*相同数据*以偏移 1 的方式在第二行复用。
- **物理结果**：通过跨 PE 行复用输入、把部分和保留在同列，原文称 RS 相比 WS 或 OS 减少 **60% 以上** SRAM 访问。

---

## 7. 对比矩阵

| 特征 | 权重驻留（WS） | 输出驻留（OS） | 行驻留（RS） |
|:---|:---|:---|:---|
| **PE 内保存什么？** | 权重 | 部分和 | 权重行与滑动输入 |
| **什么移动最多？** | 部分和、输入 | 权重、输入 | 均衡二维滑动 |
| **最适合** | 大批次、大阵列 | 输出密集层 | 高度优化的边缘 CNN |
| **实例** | Google TPU v1 | ShiDianNao | MIT Eyeriss |

---

### 代码示例：比较数据流能耗

```python
# Energy costs per data access (pJ) — from 45nm CMOS studies
ENERGY = {"register": 1, "neighbor": 2, "sram": 50, "dram": 1000}

def energy_per_mac(dataflow: str):
    """Estimate data movement energy per MAC for different dataflows."""
    if dataflow == "weight_stationary":
        return (ENERGY["register"]    # weight: stays in register
              + ENERGY["neighbor"]    # input: arrives from neighbor PE 
              + ENERGY["neighbor"])   # partial sum: passes to neighbor
    elif dataflow == "output_stationary":
        return (ENERGY["sram"]        # weight: fetched from global buffer
              + ENERGY["sram"]        # input: fetched from global buffer
              + ENERGY["register"])   # partial sum: stays in register
    elif dataflow == "naive":
        return (ENERGY["sram"]        # weight from SRAM
              + ENERGY["sram"]        # input from SRAM
              + ENERGY["sram"] * 2)   # partial sum: read + write to SRAM

for df in ["weight_stationary", "output_stationary", "naive"]:
    print(f"{df:25s}: {energy_per_mac(df):5d} pJ per MAC")
# weight_stationary       :     5 pJ per MAC
# output_stationary       :   101 pJ per MAC
# naive                   :   200 pJ per MAC
```

---

## 练习题

### 题目 1：识别数据流

> **背景**：加速器运行 1×1 逐点卷积，输出需 32 通道。设计先读取一块 1×1 权重，然后让输入图像全部像素流过阵列，最后才读取下一权重块。
>
> **任务**：
> - (a) 这是什么数据流？[1]
> - (b) 哪类数据消耗最多互连能量？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 权重驻留 WS。输入像素流过期间，权重保留于阵列。

**(b)** 部分和。它们在 PE 间移动以累加并返回存储，较宽的部分和线路消耗最多连线能量。

</details>

### 题目 2：能量预算

> **背景**：256 个 PE 需完成 4096 MAC。方案 1 为输出驻留：部分和不离开寄存器（1 pJ），权重和输入来自全局缓冲（50 pJ）。方案 2 为朴素非驻留设计，权重、输入、部分和全部经过全局缓冲。
>
> **任务**：计算两方案每 MAC 的最小数据访问能量差。[2]

<details>
<summary><b>解答</b></summary>

方案 2（朴素）：
- 输入读 50 pJ
- 权重读 50 pJ
- 部分和读 50 pJ
- 部分和写 50 pJ
- 每 MAC 共 200 pJ

方案 1（输出驻留）：
- 输入读 50 pJ
- 权重读 50 pJ
- 部分和本地读写共 2 pJ
- 每 MAC 共 102 pJ

每 MAC 差 **98 pJ**。仅固定一个操作数，就可使存储阵列访问能量接近减半。

</details>

---

译注：本章能耗、60% 收益和“最佳能效”等结论依赖访问模型与工作负载，并非普适定律。代码中 OS 假设权重与输入均从 SRAM 重读，而 WS 采用邻居传递，因此其对比不代表两类数据流的固有差距；代码寄存器成本仅计一次，练习题则计读写两次。RS 的具体输入、权重和部分和映射应结合 Eyeriss 图示理解。

[← 上一章：脉动阵列](01_systolic_arrays_tpu.zh-CN.md) | [下一章：Roofline 模型 →](03_memory_roofline_model.zh-CN.md)

[English](02_dataflow_taxonomies.md)
