# 软硬件协同设计

> **学习目标**
> - 定义软硬件协同设计范式
> - 理解算子融合如何合并层以避免 DRAM 往返
> - 识别 TVM、XLA 等神经网络编译器在异构部署中的作用
> - 理解神经架构搜索（NAS）如何指导硬件拓扑

---

## 1. 孤立思维与协同设计

传统计算机科学中，软件工程师假设硬件是神奇、完美高效的机器；硬件工程师则假设软件会提供完全稠密、可预测的数据流。

现代**软硬件协同设计**把网络拓扑、精度、数据流映射和物理芯片一起设计。

两边各自为政会导致很差的 AI 推理。例如：
- 机器学习工程师加入特殊非线性激活 $y=\text{Swish}(x)=x\sigma(x)$，争取额外 0.5% 准确率。
- 硬件工程师因面积过大，没有在 MAC 流水线中实现复杂的 $e^{-x}$ 电路。
- 结果仅为计算激活，就必须把整个数据流送回 CPU，原文形容推理速度“下降 400%”。

### 存储对齐问题

**存储对齐**是另一大挑战。硬件按块读取，如每次 64 字节。如果软件张量一行从第 63 字节开始，读取一段数据可能跨两次 DRAM 事务。

协同设计编译器自动用零**填充**张量，使逻辑数据行与物理存储体对齐，消除大量未对齐访问停顿。

---

## 2. 算子融合（层融合）

神经网络编译器最强的协同设计技术之一是**算子融合**。

考虑 ResNet 块的序列：  
`卷积 → 批归一化 → ReLU → 卷积`

### 未优化的物理执行

1. 从 DRAM 取权重和输入。
2. 执行**卷积**，将大型中间特征图写 DRAM。
3. 再读中间图，CPU 执行**批归一化**，再写 DRAM。
4. 再读，执行 **ReLU**，再写。
5. 再读，在 MAC 阵列执行**第二次卷积**。

单个像素约经历 6 次 DRAM 读写。对于 224×224×64 张量，这浪费了大量带宽。

### 融合后的执行

编译器知道批归一化只是线性式 $y=(x-\mu)\gamma/\sigma+\beta$。卷积也是 $Wx+b$，因此可预计算 BN 统计量，**直接折叠进原卷积 W 和 b**！

ReLU 又只是阈值检查。

```mermaid
sequenceDiagram
    participant D as DRAM
    participant S as SRAM/Cache
    participant A as ALU (PE)
    
    rect rgb(200, 220, 255)
    Note over D,A: Siloed Execution (Unfused)
    D->>S: Load Conv Input
    S->>A: Compute Conv
    A-->>S: Partial Sum
    S-->>D: Write Activation (TRIP 1)
    D->>S: Read Activation (TRIP 2)
    S->>A: Apply ReLU
    A-->>S: ReLU Result
    S-->>D: Write Final (TRIP 3)
    end
    
    rect rgb(220, 255, 220)
    Note over D,A: Co-Designed Execution (Fused)
    D->>S: Load Conv Input
    S->>A: Compute Conv
    Note right of A: Register-Level ReLU
    A-->>S: Fused Result
    S-->>D: Write Final (TRIP 1)
    end
```

**DRAM 往返从 3 次降到 1 次。**编译器改变软件图结构，以适配硬件流水线，这是协同设计的直接体现。

### 代码示例：把 BatchNorm 折叠进卷积

```python
import numpy as np

def fold_batchnorm(conv_w, conv_b, bn_gamma, bn_beta, bn_mean, bn_var, eps=1e-5):
    """Mathematically merge BN params into Conv weights."""
    # Precompute BN denominator
    denom = np.sqrt(bn_var + eps)
    
    # New Fused Weights: W_f = W * (gamma / sqrt(var + eps))
    fused_w = conv_w * (bn_gamma / denom).reshape(-1, 1, 1, 1)
    
    # New Fused Bias: b_f = ((b - mean) * gamma / sqrt(var + eps)) + beta
    fused_b = ((conv_b - bn_mean) * (bn_gamma / denom)) + bn_beta
    
    return fused_w, fused_b

# 1 channel conv, 3x3 filter
w = np.random.randn(1, 1, 3, 3)
b = np.array([0.5])
# BN params
mean, var = np.array([0.1]), np.array([0.2])
gamma, beta = np.array([0.8]), np.array([1.2])

f_w, f_b = fold_batchnorm(w, b, gamma, beta, mean, var)
print("Fusion complete. The hardware now only runs 1 Conv layer.")
```

---

## 3. 神经网络编译器（XLA、TVM、MLIR）

高层 PyTorch Python 如何变为融合、分块、精确调度的脉动运算？依靠专用**深度学习编译器**。

1. **XLA（加速线性代数）**：Google 张量编译器，接收 TensorFlow 或 PyTorch 图，寻找融合节点、计算寻址，并针对 TPU 编译。
2. **Apache TVM**：开源通用编译器，可接收框架导出的 ONNX 模型，搜索循环重排、分块等方案，为 ARM CPU、Nvidia GPU 或定制 FPGA 找到合适数据流。

TVM 等编译器不只是“猜”。它们还使用机器学习，在实际硬件上运行大量试验、测量张量计算耗时，以成本模型**学习**匹配硬件的编译方式。

---

## 4. 面向硬件的神经架构搜索（NAS）

协同设计的前沿是 **NAS**：不再由人手工设计 ResNet-50，而用 AI 搜索网络拓扑。

早期 NAS 只关心准确率，得到庞大、不规则、难在移动设备运行的网络。

**硬件感知 NAS** 改变目标函数，加入物理约束：
- “找出 RAM 使用少于 4 MB 的最准确模型。”
- “找出在 2 TOPS 整数加速器上达到 30 FPS 的最佳边界框检测模型。”

**MobileNetV3、EfficientNet** 等项目源于此类方法。原文描述，AI 发现用深度可分离卷积替代普通三维卷积，可平衡算力与带宽，得到天然适合边缘硬件的网络。

---

## 5. 例题：融合减少带宽

激活张量 224×224、64 通道、FP32，每值 4 字节。

**流程**：`Conv1 → ReLU → Pool → Conv2`

**A. 各自执行，无融合：**
1. Conv1 写：224×224×64×4 ≈ **12.8 MB**。
2. ReLU 读 12.8 MB、写 12.8 MB，共 **25.6 MB**。
3. Pool 读写各 12.8 MB，共 **25.6 MB**，为简便假设输入输出相同大小。
- **总 DRAM 流量约 64 MB**。

**B. 一次完成 Conv+ReLU+Pool：**
1. 芯片内部 ReLU、Pool 后，Conv1 仅写最终 **12.8 MB**。
- **总流量 12.8 MB**。

**结论**：只需把激活和池化逻辑并入卷积流水线，就使 DRAM 带宽需求减少 **5 倍**。

---

## 核心要点

- 软硬件各自孤立设计会造成存储墙上的严重瓶颈。
- **算子融合**合并相邻线性层，如卷积与 BN，或在芯片内串接激活，避免中间 DRAM 访问。
- **TVM、XLA、MLIR** 分析计算图，为特定芯片安排分块、重排和融合。
- **硬件感知 NAS** 用 AI 发现适配边缘设备 SRAM、精度和算术强度限制的网络架构。

---

## 练习题

### 题目 1：数学算子融合

> **背景**：一维卷积单权重 W=4.0、偏置 $B_{conv}=2.0$，后接一个简化 BN：乘数 γ=0.5、加数 β=1.0。
>
> **任务**：
> - (a) 输入 X=3，顺序执行卷积得 y，再 BN 得 z，各是多少？[1]
> - (b) 推导融合权重与偏置。[2]
> - (c) 证明融合后一步产生相同 z。[1]

<details>
<summary><b>解答</b></summary>

**(a)** 顺序执行：
- $y=4\times3+2=14$
- $z=0.5\times14+1=\mathbf8$

**(b)** 融合参数：
- $z=\gamma(WX+B_{conv})+\beta$
- 展开为 $z=(\gamma W)X+(\gamma B_{conv}+\beta)$
- 对应单个卷积 $z=W_{fused}X+B_{fused}$
- $W_{fused}=0.5\times4=\mathbf2$
- $B_{fused}=0.5\times2+1=\mathbf2$

**(c)** 验证：
- $z=2\times3+2=\mathbf8$
- 结果相同，只需 1 次而非 2 次 MAC，还节省两操作间一次 DRAM 往返。

</details>

### 题目 2：打断融合的操作

> **背景**：编译 Transformer，计算图为 `MatMul → Add → Softmax → MatMul`。
>
> **任务**：
> - (a) 为什么 Softmax 比 ReLU 更难融合进脉动流水线？[1]
> - (b) 编译器遇到 Softmax 时，DRAM 流量怎样变化？[1]

<details>
<summary><b>解答</b></summary>

**(a) 全局与局部**：ReLU 是逐点操作，只需当前值；Softmax 要先得到**整个向量指数之和**，才可归一化任一输出，形成全局同步点，难以直接按普通脉动流式处理。

**(b) 流水线排空**：传统实现把中间 MatMul 结果写回 DRAM，CPU 或专用向量单元读取整向量、求最大值、指数和、写回，然后才能启动下次 MatMul。Softmax 像**存储墙**，打断融合链。

</details>

---

译注：BN 折叠适用于推理时统计量固定的情况；标准公式分母为 $\sqrt{\mathrm{var}+\epsilon}$，代码已体现。Softmax 并不必然回写 DRAM，模块 7 的在线 Softmax/Flash Attention 正是反例。存储对齐的额外事务取决于访问宽度和跨界情况。原文“下降 400%”不是合理的速度下降百分比，意在强调回退开销。深度可分离卷积也不是首次由 NAS 发明。缺失的第 1 题折叠闭合已补齐。

[← 上一章：数据复用与循环分块](03_loop_tiling_reuse.zh-CN.md) | [下一模块：神经形态计算 →](../MODULE_6_NEUROMORPHIC/README.zh-CN.md)

[English](04_hw_sw_codesign.md)
