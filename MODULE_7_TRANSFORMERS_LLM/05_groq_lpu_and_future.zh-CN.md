# Groq LPU 与推理的未来

> **学习目标**
> - 回顾 LLM 推理中 HBM 和 GPU 带宽的根本限制
> - 理解 Groq LPU 如何用大量分布式 SRAM 代替 DRAM
> - 定义执行确定性，理解编译器如何代替硬件动态调度

---

## 1. 再看 GPU 困境

我们已知，自回归 LLM 文本生成本质上受存储限制。

GPU 生成单词元时：
1. 将数十亿权重从慢 HBM/DRAM 取到快 SRAM。
2. 将会话历史 KV 也从 HBM 取到 SRAM。
3. 强大的 GPU 很快完成矩阵乘法。
4. 再等待下一词元所需数据从 HBM 到达。

Nvidia H100 算力接近 1 PetaFLOP，即 $10^{15}$ 次运算量级。但原文称对单用户、批大小 1，可能 95% 时间空闲等待权重跨总线。

---

## 2. LPU 登场

2024 年 Groq 以约每秒 500～1000 词元的 LLM 生成速度吸引关注，原文称约比普通云 GPU 快 10 倍。

它依靠定制 **LPU（语言处理单元）**架构。

### 大胆选择：移除 DRAM

工程师面对存储墙，决定**完全移除 DRAM**。

单颗 LPU 的 HBM 为 **0 GB**，改为约 **230 MB** 超快片上 SRAM。

**物理特征：**
- HBM 数据到 ALU 需数百周期。
- 本地 SRAM 到 ALU 约 1 周期。
- 原文给出 Groq 片上带宽约 **80 TB/s**，对比 H100 的约 **3 TB/s** HBM。

```mermaid
flowchart TD
    subgraph Traditional AI GPU
        direction LR
        D["HBM / DRAM (80 GB)"] <--> |"Bottleneck (3 TB/s)"| S["Small SRAM (50 MB)"]
        S <--> ALU((Compute))
    end
    
    subgraph Groq LPU
        direction LR
        NO["No DRAM :("] -.-x|Deleted| SS["Massive Distributed<br/>SRAM (230 MB)"]
        SS <--> |"80 TB/s Highway!"| G_ALU((Compute))
    end
    
    style D fill:#F44336,color:#fff
    style SS fill:#4CAF50,color:#fff
```

### 横向扩展要求

Llama-3 70B 仅权重就约 140 GB，230 MB SRAM 怎么放得下？

**单芯片放不下，需要数百颗，原文举 800 颗。**

Groq 将权重分布到大量 LPU SRAM，而非放入几颗 GPU 的 DRAM。生成词元时，数据在芯片间快速流动，执行所需矩阵计算。

---

## 3. 高确定性软件

除大量 SRAM，Groq 依靠**编译器驱动的确定性**。

普通 CPU/GPU 使用**硬件动态调度**，提前搬运、预测分支、运行时处理缓存缺失，需要占面积与功率的分支预测器、缓存控制器等复杂逻辑。

原文将 LPU 描述为硬件层面“简单”：没有缓存控制器和分支预测器。编译器在运行前分析网络图，精确计算每份数据在哪个周期到达哪个 ALU。

**芯片收益：**
原文称普通 GPU 约 20%～30% 面积管理动态调度。把负担移到**软件编译器**，可增加更多 ALU 和 SRAM。
这体现“软件定义硬件”：硬件执行预先编排的数据调度。

### 代码示例：模拟静态 TSP 调度

```python
import collections

def simulate_groq_schedule(layers):
    """
    Simulate the deterministic travel of a token 
    through a chain of LPU chips.
    """
    # In a Groq LPU, there are 0 cache misses.
    # Every operation takes EXACTLY N cycles.
    TIME_PER_LAYER_MS = 1.2 # Constant!
    
    total_time = 0
    print("Cycle | Action             | Chip ID | Arrival Time")
    print("-" * 52)
    
    for i in range(layers):
        total_time += TIME_PER_LAYER_MS
        action = f"Compute Layer {i+1}"
        chip_id = i % 8 # Distributed across 8 chips
        print(f"{i*100:5} | {action:18} | {chip_id:7} | {total_time:6.2f} ms")

# Simulate a 12-layer attention block
simulate_groq_schedule(12)
```

---

## 4. AI 硬件的未来

CPU → GPU → TPU → LPU/神经形态芯片的演变，反映与物理限制的持续较量。

面向 AGI 的扩展中，架构分化为：
1. **训练加速器 GPU/TPU**：追求大规模并行吞吐、HBM 扩展、处理海量数据。
2. **推理加速器 LPU**：重视延迟、减轻存储墙，为用户提供即时、确定性生成。
3. **边缘 AI，神经形态/CIM/NPU**：通过存储共置、稀疏与生物启发，把瓦级降至毫瓦，使 AI 依靠电池运行。

---

## 5. 例题：规模效应与 SRAM 总拥有成本

假设每天服务 **100 万词元**。

**情境 A：1 颗传统 GPU（A100/H100）**
- **硬件成本**：每颗 30,000 美元。
- **速度**：30 词元/秒。
- **利用率**：100%。
- **延迟**：33 ms/词元。
- **每词元成本**：中等。

**情境 B：640 颗 Groq LPU（SRAM 集群）**
- **硬件成本**：整机架约 1000 万美元。
- **速度**：500 词元/秒。
- **延迟**：2 ms/词元。
- **每词元成本**：基础设施很高，但运行能耗很低。

**原文结论**：为追求有即时体验的实时 AI 智能体，需要支付“SRAM 税”。DRAM 每字节便宜，SRAM 则可节省用户等待时间。

---

## 核心要点

- 自回归生成严重**受存储限制**，GPU 算力强却等待 HBM。
- **Groq LPU** 用大规模本地 SRAM 替代 DRAM 路径。
- 为完整容纳大型模型，需数百互联芯片，以更高前期成本换低批次推理速度。
- **确定性**在执行前通过软件安排数据流，减少硬件调度复杂度、提高芯片效率。

---

## 练习题

### 题目 1：生成词元的时间

> **背景**：每词元需恰好读一次 100 GB 权重，两架构 ALU 都无限快，0 ms 计算，唯一限制是带宽。
>
> GPU 从 HBM 读，3.0 TB/s；LPU 集群从分布式 SRAM 读，80 TB/s。
>
> **任务**：分别计算单词元延迟，并换算词元/秒。

<details>
<summary><b>解答</b></summary>

**A. GPU：**
- 100 GB = 0.1 TB。
- 时间 0.1/3.0 = **0.0333 秒，约 33 ms/词元**。
- 速度 1/0.0333 = **30 词元/秒**。

**B. LPU：**
- 时间 0.1/80 = **0.00125 秒，1.25 ms/词元**。
- 速度 **800 词元/秒**。

*在题设带宽主导模型下，SRAM 方案快约 26 倍。*

</details>

---

### 题目 2：软硬件边界

> **背景**：Groq 强调确定性执行。
>
> **任务**：
> - (a) 无分支预测、无缓存的芯片，编译器未按准确时间提供数据会怎样？[1]
> - (b) 为什么原文称这种架构在传统意义上“无指令”？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 原文形容硬件“看不见”错误，会对线上当时的数据运算，产生错误输出，正确性依赖编译器安排。

**(b)** 传统 CPU 需取出 `ADD`、译码、执行；原文把 LPU 的“指令”比作**调度表**，芯片按预设物理连接序列工作，将重点从动态译码调度转为预编排的数据移动。

</details>

---

译注：规格、价格和速度均按原文记录，不是最新参数或采购建议；性能依赖模型、精度、批次与系统规模。80 TB/s 片上带宽与 3 TB/s HBM 并非相同层次，分布式系统还受互连和调度限制。无分支预测或缓存并不意味着“无指令”或必然对电气噪声运算，题目表述过度简化。每天 100 万词元要求平均约 11.57 词元/秒，原文例题并未提供足够运行功耗等数据来严格计算总拥有成本。容量估算和数百芯片例子只用于说明扩展代价。

[← 上一章：视觉 Transformer](04_vision_transformers_vit.zh-CN.md) | **[返回课程首页](../README.zh-CN.md)**

[English](05_groq_lpu_and_future.md)
