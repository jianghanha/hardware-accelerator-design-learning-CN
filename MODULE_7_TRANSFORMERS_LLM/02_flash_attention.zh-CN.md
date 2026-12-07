# Flash Attention

> **学习目标**
> - 理解标准 GPU 注意力为何受 HBM/DRAM 读写限制
> - 解释内核融合及注意力融合的困难
> - 分析 Flash Attention 如何用硬件感知分块和重计算绕过存储墙

---

## 1. HBM 瓶颈

上章介绍，标准实现以 PyTorch/CUDA 的独立 GPU 内核序列执行自注意力：

1. QKᵀ 得 S，把 S 写回容量大但较慢的 HBM。
2. 读取 S，计算指数、求和，将分母写 HBM，即 Softmax 第一步。
3. 读 S 与分母，除法归一化，写 P，即 Softmax 第二步。
4. 读 P、V，相乘后写输出 O。

```mermaid
flowchart TD
    subgraph HBM ["HBM (Slow DRAM)"]
        QKV["Q, K, V"] 
        S["Huge N x N (S)"]
        P["Huge N x N (P)"]
        O["Result (O)"]
    end
    
    subgraph SRAM ["SRAM (Fast, Small Cache)"]
        ALU(("GPU ALUs"))
    end
    
    QKV -->|Read| ALU
    ALU -->|Write| S
    S -->|Read| ALU
    ALU -->|Write| P
    P -->|Read| ALU
    ALU -->|Write| O
    
    style S fill:#F44336,color:#fff
    style P fill:#F44336,color:#fff
```

**注意大量箭头！**S、P 两个 N×N 中间矩阵多次完整读写 HBM，流量限制硬件性能。

---

## 2. 内核融合与 Softmax 难题

模块 5 的**内核融合**把多个步骤在快速 SRAM 中串联，避免写中间值到 HBM。

**为什么注意力难融合？**
因为 Softmax 的分母需整行分数指数之和。整行 Softmax 完成前，不能得到最终归一化概率去乘 V。N 很大时，试图保存整行求和可能耗尽 SRAM。

---

## 3. Flash Attention：突破

2022 年研究者提出 **Flash Attention**，与 GPU 存储层次共同设计的算法优化。

它用**分块**和**稳定 Softmax 重计算**两项技术消除主要 HBM 瓶颈。

### 分块

把 Q、K、V 拆成适合 SRAM 的小块。不一次算完整 N×N，而用一块 Q 与一块 K 计算小型 S 子块。

### Softmax 技巧（数值稳定计算）

整行依赖下如何对块做 Softmax？

使用**在线 Softmax**，在 SRAM 保存两个运行变量：
1. m(x)：当前已见行元素的最大值。
2. l(x)：当前的指数累加和。

读取下一块后，更新最大值，按新最大值重缩放此前的和，并追溯调整部分结果。

**为何允许重计算？**
传统优化避免重复工作，但存储墙时代，**计算便宜，搬运昂贵**。原文称多算一次 Softmax 比完整 N×N 写 DRAM 再读快 100 倍。这是其看似反直觉的核心认识。

```mermaid
flowchart LR
    subgraph HBM
        B["Q, K, V Blocks"]
    end
    
    subgraph SRAM / Compute
        direction TB
        L1["Load tile of Q, K, V"]
        L2["Compute tile of S"]
        L3["Update running max (m) & sum (l)"]
        L4["Compute partial Softmax"]
        L5["Multiply by tile of V"]
        
        L1 --> L2 --> L3 --> L4 --> L5
    end
    
    B -->|"One way trip!"| L1
    L5 -->|"Streaming Output"| FINAL["Final Output (O)"]
```

### 结果：不保存完整 N×N

S、P 的完整 N×N 矩阵**从不写入 HBM**，只在 SRAM 分块产生、处理、消费。最终 N×d 输出 O 才写回 HBM。

### 代码示例：模拟在线 Softmax

```python
import numpy as np

def online_softmax_step(m_prev, l_prev, p_prev, tile_scores):
    """
    Simulate updating the softmax denominator and scaling 
    previous partial results without having the full row.
    """
    # 1. Find local max of new tile
    m_tile = np.max(tile_scores)
    
    # 2. Update global max
    m_new = max(m_prev, m_tile)
    
    # 3. Scale previous sum and partial result to the new max
    l_new = l_prev * np.exp(m_prev - m_new) + np.sum(np.exp(tile_scores - m_new))
    
    # The actual hardware then rescales the output P based on l_new/l_prev
    return m_new, l_new

# Imagine processing two tiles of scores: [2, 4] and [1, 5]
row_tile_1 = np.array([2.0, 4.0])
m1, l1 = np.max(row_tile_1), np.sum(np.exp(row_tile_1 - np.max(row_tile_1)))

print(f"After Tile 1: Max={m1}, SumExp={l1}")

row_tile_2 = np.array([1.0, 5.0])
m2, l2 = online_softmax_step(m1, l1, None, row_tile_2)

print(f"After Tile 2: Max={m2}, SumExp={l2}")
# This allows us to keep computing without ever storing the full row!
```

---

## 4. 例题：N=32k 时的存储流量

序列 **32,768**，隐藏维度 **1,024**。

**标准注意力：**
1. 写分数 N²，约 10.7 亿元素。
2. Softmax 读分数，约 10.7 亿。
3. 写概率，约 10.7 亿。
4. 乘 V 时读概率，约 10.7 亿。
- **中间流量**：约 42.8 亿元素 ×2 字节 = **8.5 GB**。

**Flash Attention：**
1. 加载 Q、K、V，3Nd，原文约计 9800 万元素。
2. 写 O，Nd，约 3200 万。
- **总流量**：约 1.3 亿 ×2 = **0.26 GB**。

**原文结论**：该层 HBM 流量减少 **32 倍**，GPU 不再等总线，而持续计算。

---

## 核心要点

- 标准注意力将 O(N²) 中间矩阵反复移出/移入芯片，受 HBM 读写限制。
- **Flash Attention** 使注意力数学结构适配 SRAM/HBM 物理边界。
- **分块**让存储按小块处理。
- **在线 Softmax**使部分结果可立即与 V 结合。
- 不物化完整 N×N，可使 Transformer 训练和推理加速约 **2～4 倍**。

---

## 练习题

### 题目 1：HBM 流量减少

> **背景**：比较单注意力头的普通 PyTorch 实现与 Flash Attention，序列 N、隐藏维度 d。
>
> **任务**：无需精确代数，解释两者 HBM 读写字节量为何有不同增长行为。

<details>
<summary><b>解答</b></summary>

- **标准注意力**：HBM 分配 N×N 的 S、P，多个内核反复读写，流量按 **O(N²)** 增长。
- **Flash Attention**：Q、K、V 是 N×d，输出 O 也是 N×d；N×N 子块仅临时在 SRAM 存在。原文据此认为总线只传核心序列，流量为 **O(N)**。
- 原文总结为将带宽复杂度从平方改为线性。

</details>

### 题目 2：块大小约束

> **背景**：自研 ASIC 只有 **512 KB SRAM**，同时加载 Q、K、V 三块，各为 B×d，FP16 每值 2 字节，d=1024。
>
> **任务**：只考虑三块，最大块高度 B 是多少？[2]

<details>
<summary><b>解答</b></summary>

- SRAM = 512×1024 = 524,288 字节。
- 每块 B×1024×2 = 2048B 字节。
- 3×2048B ≤ 524,288。
- B ≤ 85.3。
- **选择 B=64**，满足 2 的幂以便寻址。

</details>

---

译注：Flash Attention 不将完整 N×N 写 HBM，但实际 Q/K/V 块会按调度重读，因此第 4 节“各读一次”的 0.26 GB 是简化下界，不能普遍断言 HBM 流量 O(N)。实际 IO 复杂度还依赖 SRAM 容量和头维度。在线 Softmax 在前向重缩放统计量与输出，训练反向的重计算又是另一机制；代码仅演示 m、l 更新，没有完整注意力输出。第 2 题还需额外容纳分数块、输出和统计量，真实可用 B 更小。速度倍率依赖场景。第 1 题折叠闭合已补齐。

[← 上一章：自注意力硬件](01_self_attention_hardware.zh-CN.md) | [下一章：LLM 推理 KV 缓存 →](03_kv_cache_inference.zh-CN.md)

[English](02_flash_attention.md)
