# 自注意力硬件

> **学习目标**
> - 理解核心公式 $Attention(Q,K,V)=\text{softmax}(QK^T/\sqrt{d_k})V$
> - 分析注意力各计算阶段及其硬件映射
> - 识别序列长度 O(N²) 增长为何冲击传统存储架构

---

## 1. 核心公式

CNN 的滤波器滑过图像，检查*局部*像素；Transformer 中每个 token（词元）查看整个序列的*所有其他词元*，理解全局上下文。

这由**自注意力机制**实现。

含 N 个词元的输入，通过学习的权重矩阵，把每个词元投影为三个向量：
- **Q（查询）**：我在其他词元中寻找什么。
- **K（键）**：我拥有什么别人可能需要的信息。
- **V（值）**：我的实际内容。

> **图书馆检索类比**：查询是研究主题，如“AI 硬件”；键是书脊标题；值是书中信息。将查询与所有标题比较，得到每本书的匹配分数，再读取相关书籍内容。

硬件计算：
$$Attention(Q,K,V)=\text{softmax}\left(\frac{Q\cdot K^T}{\sqrt{d_k}}\right)\cdot V$$

$d_k$ 是键向量维度，用于缩放以保持梯度稳定。

---

## 2. 硬件映射：四个阶段

GPU、TPU 将公式拆为四个计算内核，在 SIMD ALU 和存储层次间频繁交互。

```mermaid
flowchart TD
    subgraph The QK_Phase ["The QK^T Phase"]
        Q["Q Matrix (N x d)"] --> MUL1(("Matrix Multiply"))
        K["K^T Matrix (d x N)"] --> MUL1
        MUL1 --> S["Scores: S = QK^T (N x N)"]
    end
    
    subgraph The Softmax_Phase ["The Softmax Phase"]
        S --> SCALE["Scale by Square Root of d_k"]
        SCALE --> SM["Softmax (Row-wise Exponentiation)"]
        SM --> P["Probabilities: P (N x N)"]
    end
    
    subgraph The Value_Phase ["The Value Phase"]
        P --> MUL2(("Matrix Multiply"))
        V["V Matrix (N x d)"] --> MUL2
        MUL2 --> OUT["Output: O (N x d)"]
    end
    
    style S fill:#F44336,color:#fff
    style P fill:#F44336,color:#fff
    style OUT fill:#4CAF50,color:#fff
```

### 阶段 1：分数计算 QKᵀ

大型矩阵乘法。
- **尺寸**：Q 为 N×d，Kᵀ 为 d×N。
- **硬件特征**：受计算限制，大型脉动阵列执行点积。
- **输出**：N×N 矩阵。

### 阶段 2/3：缩放与 Softmax

硬件缩放数值、计算指数 $e^{x_i}$，求和后相除得到概率。
- **硬件特征**：高度受存储限制。指数需特殊函数单元 SFU；Softmax 分母需要读取整行 N 个值、求和、保存，再重读以归一化。

### 阶段 4：组合值 PV

将 N×N 概率矩阵乘 N×d 的 V。
- **硬件特征**：再次为受计算限制的矩阵乘法。

---

## 3. O(N²) 硬件危机

中间分数 S 和概率 P 的尺寸都是 **N×N**。

这是硬件设计的薄弱点：**注意力矩阵随序列长度平方增长**。

- N=1k：100 万元素。
- N=8k：6400 万元素。
- N=100k：**仅一层就 100 亿元素**。

**物理墙：**
GPU 算力巨大，但片上 **SRAM（L1/L2）**很小，原文给出常见范围 **20～100 MB**。N×N 很快超出 SRAM，只能“溢出”到 **HBM/DRAM**，原文称慢 100 倍、耗能高 100 倍。

**后果：**
GPU 计算部分矩阵后，不断送到片外 HBM，又立刻读回执行 Softmax。

标准注意力可能将 90% 时间用于搬运中间矩阵，而非计算最终结果。

### 代码示例：计算“平方墙”

```python
def calculate_attention_memory(N, heads=12, byte_precision=2):
    """Calculate memory footprint of the intermediate NxN attention matrix."""
    elements = heads * (N ** 2)
    bytes_total = elements * byte_precision
    return bytes_total / (1024 ** 2)  # Return in MB

for n in [512, 1024, 4096, 16384]:
    mb = calculate_attention_memory(n)
    print(f"Sequence Length {n:5} | Memory: {mb:8.2f} MB")

# At 16k tokens, we need 6GB just for a single layer's intermediate scores!
```

---

## 4. 例题：注意力存储墙

GPU 有 **40 MB SRAM**、**2,000 GB/s HBM**，序列 N=8192。

**1. 矩阵大小：**
- 8192² = 67,108,864 元素。
- FP16 每值 2 字节，约 **134.2 MB**。

**2. SRAM 溢出：**
- 134.2 MB > 40 MB，连一个头的完整注意力矩阵也放不下。
- 必须计算分数、写 DRAM、读回 Softmax、再写。

**3. 流量拥堵：**
- 简化流量 = 分数写 + Softmax 读 + Softmax 写 + 值组合阶段读概率。
- 134 MB ×4 = **536 MB**。
- 即使 2000 GB/s，每个头、96 层都传输这些中间值，也造成拖慢 LLM 训练的 HBM 瓶颈。

---

## 核心要点

- 自注意力本质是两次大型矩阵乘法，中间以 Softmax 连接。
- 中间 **N×N 矩阵**表示每个词元对所有其他词元的注意力。
- 带来 **O(N²) 存储与计算需求**。
- 完整矩阵超出 SRAM 时，传统实现严重**受存储限制**。

---

## 练习题

### 题目 1：存储占用增长

> **背景**：估算一层多头注意力在乘 V 前，单独保存中间 N×N 概率矩阵 P 的存储。
>
> **参数**：隐藏维度 1024、FP16 每值 2 字节、批大小 1、12 个头。
>
> **任务**：
> - (a) N=512 时全部头共需多少存储？[1]
> - (b) N=32,768 时呢？[2]

<details>
<summary><b>解答</b></summary>

**(a) 短序列：**
- 每头 512² = 262,144 元素。
- 12 头共 3,145,728 元素。
- ×2 = **6,291,456 字节，约 6.3 MB**。
- 可轻松放入 GPU 缓存。

**(b) 长序列：**
- 每头 32,768² = 1,073,741,824 元素。
- 12 头共 12,884,901,888 元素。
- ×2 = **25,769,803,776 字节，约 25.8 GB**。
- 远超 SRAM，仅一层就需大量 DRAM 存储与传输。

</details>

### 题目 2：Softmax 分块约束

> **背景**：在脉动阵列优化 $e^{x_i}/\sum e^{x_j}$。
>
> **任务**：
> - (a) 本地 SRAM 只有前半行时，为何不能得到第一元素最终 Softmax？[1]
> - (b) ReLU 有何不同，能分块吗？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 需要整行**全局和**作分母，看完最后元素才能知道最终归一化值。原文称这一全局依赖迫使整个 N×N 矩阵物化到存储。

**(b)** 能。ReLU 是**逐点**操作，`max(0,x)` 只依赖 x，无需其他值，因此易于分块和融合；普通 Softmax 则会打断简单融合链。

</details>

---

译注：整行依赖并不迫使完整 N×N 矩阵写入 HBM，下章在线 Softmax 即可避免。是否受计算/存储限制以及速度、能耗比例依赖尺寸与实现，90% 不是保证。头数与隐藏维度在标准等宽多头设计中通常需整除，1024/12 不为整数，但不影响题目单独估算 P 的数量。第 1 题折叠闭合已补齐。

[← 返回模块目录](README.zh-CN.md) | [下一章：Flash Attention →](02_flash_attention.zh-CN.md)

[English](01_self_attention_hardware.md)
