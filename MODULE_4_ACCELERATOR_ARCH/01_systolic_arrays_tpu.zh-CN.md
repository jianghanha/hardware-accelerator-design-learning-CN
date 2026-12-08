# 脉动阵列与 Google TPU


> **学习目标**
> - 理解脉动阵列的基本概念及数据如何逐拍流过
> - 在二维处理单元（PE）网格中动态跟踪矩阵乘法
> - 解释脉动阵列为何比全连接树形乘法器更易扩展
> - 分析最初 Google TPU v1 的架构，尤其是 256×256 阵列
> - 计算吞吐量并理解延迟与吞吐量权衡

---

## 1. 加速器跳动的心脏

**Systolic** 源于医学术语 *systole*，指心脏有节奏的收缩泵血。**脉动阵列硬件架构**中，数据有节奏地流过处理单元网络，如血液流经心血管系统。

总体而言，脉动阵列是紧耦合 PE 构成的密集网格。它不在每次运算时从全局存储取出全部数据，而让数据逐拍扫过网格。每个 PE 计算部分结果，传给邻居，再以规律时钟节拍从另一邻居接收新输入。

```mermaid
flowchart TD
    subgraph Data Flow
        direction LR
        In[Inputs] -->|"Pulse (Cycle 1)"| PE1
        PE1 -->|"Pulse (Cycle 2)"| PE2
        PE2 -->|"Pulse (Cycle 3)"| PE3
        PE3 -->|"Results"| Out[Outputs]
    end
    
    style PE1 fill:#2196F3,color:#fff
    style PE2 fill:#FF9800,color:#fff
    style PE3 fill:#4CAF50,color:#fff
```

### 1.1 为什么不用普通矩阵乘法器？

模块 2 构建了完全并行的点积单元，即一排乘法器接入加法树。这种方法有根本缺陷：**连线路由**。

若用完全并行树构建大型 256×256 MAC 阵列：
- 需要庞大连线网络，把 256 个输入同时送至全部 256 行
- 加法树需要大量跨芯片连线路径
- 高频下驱动信号跨芯片到达数千接收者（高扇出），时间和能量成本太高

**脉动阵列解决连线问题：**
- **局部通信**：每个 PE 仅连接上下左右的**直接邻居**。不再像演讲者同时对 256 人喊话，而是每人向身边人低声传话。
- **低电容**：连线极短，延迟以皮秒计，发热少，时钟快。
- **可扩展性**：更大阵列无需重设计复杂连线树，只需像积木一样继续平铺 PE。

---

## 2. 处理单元（PE）剖析

脉动阵列 PE 通常很简单。经典矩阵乘法阵列中只做一件基本工作：**乘加（MAC）**。

本章采用输入向右、部分和向下传递的权重驻留 PE：
- `Weight (W)`：本地保存的权重
- `Input (X)`：从左到达，参与乘法后向右传递
- `Partial Sum (Y)`：从上到达，与乘积相加后向下传递

```mermaid
flowchart TD
    subgraph PE ["Processing Element"]
        X_in["X_in (from West)"]
        Y_in["Y_in (from North)"]
        
        MAC["W × X_in + Y_in"]
        W[("Store: W")]
        
        X_out["X_out (to East)"]
        Y_out["Y_out (to South)"]
        
        X_in --> MAC
        W --> MAC
        Y_in --> MAC
        
        X_in -.->|Register| X_out
        MAC -->|Register| Y_out
    end
    
    style PE fill:#ECEFF1,stroke:#607D8B,stroke-width:2px
    style MAC fill:#FF9800,color:#fff
```

每个时钟上升沿，PE 锁存邻居的新输入，在本周期计算，并提供输出供下一邻居在下一个边沿锁存。

---

## 3. 跟踪脉动阵列运行

跟踪 3×3 阵列计算 `Y = W × X`：W 为 3×3，X 是连续的 3×1 向量流。

对于**权重驻留**阵列：
1. **按转置布局预加载权重**：物理 `PE(r,c)` 保存数学矩阵中的 `W(c,r)`，即阵列实际保存 `Wᵀ`。这里 r 是物理行，c 是物理列；W 的一行必须放在阵列的一列，才能沿列累加得到一个输出。
2. 输入需以**错位**形式送入，保证对齐。

```text
数学权重 W：                 PE 内实际保存的权重 Wᵀ：
W₁₁  W₁₂  W₁₃               W₁₁  W₂₁  W₃₁
W₂₁  W₂₂  W₂₃               W₁₂  W₂₂  W₃₂
W₃₁  W₃₂  W₃₃               W₁₃  W₂₃  W₃₃
                               ↓    ↓    ↓
                              y₁   y₂   y₃
```

**转置的是权重在硬件里的摆放方式，数学目标仍然是 `Y = W × X`。**这不是所有脉动阵列都必须采用的布局，而是本章数据流方向与列向量记法共同决定的映射。

### 错位要求

若周期 1 同时向第一列送入 `x₁`、`x₂`、`x₃`，`x₁` 到达 `PE₁₁` 时，`x₂` 也到达 `PE₂₁`。但第一行部分和还没来得及传至第二行！

为同步，`x₂` 延迟 1 周期，`x₃` 延迟 2 周期。

> **类比**：一列花样游泳运动员站在池边。如果同时入水，会与泳道中的人碰撞；改为相隔 1 秒入水，第二个人到达中间时，第一个已前进。

```
          Time →
Row 1:    x₁_t1  x₁_t2  x₁_t3 ...
Row 2:      -    x₂_t1  x₂_t2 ...
Row 3:      -      -    x₃_t1 ...
```

### 逐拍模拟

观察向量 `[x₁,x₂,x₃]^T` 流过预载权重的 `3x3` 阵列。

```mermaid
flowchart TD
    
    subgraph Cycle 1
        X1["x₁"] --> PE11["PE₁₁(W₁₁)"]
        PE11 --> |"部分和 x₁W₁₁（下一周期到达）"| PE21["PE₂₁ 保存 W₁₂"]
        style PE11 fill:#4CAF50,color:#fff
        style X1 fill:#4CAF50,color:#fff
    end
```

以下假设权重已加载、每个 PE 每周期完成一次乘加，上方边界部分和为 0。输入与部分和经寄存器传递，在下一周期到达邻居；表述中的“周期 t 输出”指周期 t 结束时结果就绪。

**周期 1**：`x₁` 进入保存 `W₁₁` 的 `PE₁₁`，计算部分和 `x₁W₁₁`。周期结束后，输入向右、部分和向下发送。

**周期 2**：
- `x₁` 向右到 `PE₁₂`
- 部分和 `x₁W₁₁` 到 `PE₂₁`
- **关键是** `x₂` 恰好也此时进入 `PE₂₁`
- `PE₂₁` 保存的是 **`W₁₂`**，计算 `x₂W₁₂ + x₁W₁₁`
- 同时，`PE₁₂` 保存 `W₂₁`，计算第二个输出的首项 `x₁W₂₁`

**周期 3**：
- `x₁` 向右到 `PE₁₃`
- `x₂` 向右到 `PE₂₂`
- `x₃` 进入 `PE₃₁`
- `PE₃₁` 保存 **`W₁₃`**，计算 `x₃W₁₃ + (x₂W₁₂+x₁W₁₁)`，得到完整的 `y₁`
- 同时，`PE₂₂` 计算 `x₂W₂₂ + x₁W₂₁`；`PE₁₃` 计算 `x₁W₃₁`

**周期 4**：`PE₃₂` 计算 `x₃W₂₃ + x₂W₂₂ + x₁W₂₁`，输出 `y₂`；第三列仍在累加。

**周期 5**：`PE₃₃` 计算 `x₃W₃₃ + x₂W₃₂ + x₁W₃₁`，输出 `y₃`。

因此，**一个 3×1 向量的首个输出在周期 3 就绪，全部输出在周期 5 就绪**。若 X 包含 B 个列向量，每周期开始送入下一个向量，N×N 阵列完成全部输出需要 **`B + 2N - 2`** 周期。只有 B=N，即两个 N×N 矩阵相乘时，才简化为 **`3N - 2`**；3×3 情况为 7 周期。

上述时间不计权重预加载、换块及存储停顿。足够长的连续输入流在填满后的稳定阶段可以达到每个 PE 每周期一次 MAC；包含启动和排空的整段任务并非 100% 利用率。

### 代码示例：模拟脉动数据错位

```python
import numpy as np

def systolic_matmul(W, X):
    """逐周期模拟 Y=WX：W 为非空 N×N，X 为 N×B，采用浮点教学模型。"""
    W = np.asarray(W, dtype=float)
    X = np.asarray(X, dtype=float)
    if W.ndim != 2 or W.shape[0] == 0 or W.shape[0] != W.shape[1]:
        raise ValueError("W 必须是非空方阵")
    if X.ndim != 2 or X.shape[0] != W.shape[1] or X.shape[1] == 0:
        raise ValueError("X 必须是 N×B 矩阵，且 B 至少为 1")

    size = W.shape[0]
    batch = X.shape[1]
    pe_weights = W.T.copy()  # 物理 PE[row, col] 保存 W[col, row]
    inputs = np.zeros((size, size))
    partial_sums = np.zeros((size, size))
    Y = np.zeros((size, batch))

    for cycle in range(batch + 2 * size - 2):
        # 先读取上一周期寄存器，输入右移、部分和下移。
        next_inputs = np.zeros_like(inputs)
        next_inputs[:, 1:] = inputs[:, :-1]
        for row in range(size):
            vector_index = cycle - row  # 第 row 行输入错开 row 周期
            if 0 <= vector_index < batch:
                next_inputs[row, 0] = X[row, vector_index]

        sums_from_above = np.zeros_like(partial_sums)
        sums_from_above[1:, :] = partial_sums[:-1, :]
        next_sums = next_inputs * pe_weights + sums_from_above

        # 底行第 col 列给出第 col 个输出；不同列就绪时间不同。
        for col in range(size):
            vector_index = cycle - (size - 1) - col
            if 0 <= vector_index < batch:
                Y[col, vector_index] = next_sums[-1, col]

        inputs = next_inputs
        partial_sums = next_sums
    return Y

# 数学权重保持原样，函数内部负责按转置布局加载。
W = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = np.array([[1], [2], [3]])
print("Systolic result:", systolic_matmul(W, X).flatten())
print("NumPy verify:  ", (W @ X).flatten())
# 两者均输出 [14. 32. 50.]；模拟用 5 周期，不含权重加载。
```

---

## 4. Google TPU v1 架构

2017 年 Google 公开了 **TPU v1（张量处理单元）**的架构。它是一款里程碑芯片，原文称其曾支持 AlphaGo。

TPU v1 专门为推理设计，核心是庞大的 **256×256 脉动阵列**。

### 4.1 TPU v1 规格

| 组件 | 规格 |
|:----------|:--------------|
| 逻辑 | 256×256 脉动阵列，65,536 MAC |
| 精度 | 8 位整数（INT8） |
| 时钟 | 700 MHz |
| 峰值性能 | 92 TOPS |
| 片上存储 | 24 MB SRAM（权重与激活） |
| 片外总线 | 34 GB/s 存储带宽 |

### 4.2 TPU 如何加载数据

TPU v1 使用**权重驻留**数据流，下章将详述：

1. **读取权重**：从存储器读取 64 KB 权重块，自上而下载入 256×256 网格。
2. **激活脉动**：激活值（X 矩阵）从左侧流入。
3. **累加**：激活与静止权重相乘，部分和逐步向下流动并累加。
4. **排空**：完整和从底部输出，经过 ReLU 等非线性单元后回到存储器。

```mermaid
flowchart TD
    subgraph Google TPU v1 Core
        UB["24MB Unified Buffer<br/>(Activations)"]
        WG["Weight FIFO<br/>(From DRAM)"]
        
        UB -->|"Read X"| SA
        WG -->|"Load W"| SA
        
        SA["256 × 256<br/>Systolic MAC Array"]
        
        SA -->|"Drain Y"| ACC["4 MB Accumulators"]
        ACC -->|"ReLU / Pool"| UB
    end
    
    style SA fill:#E91E63,stroke:#fff,stroke-width:2px,color:#fff
    style UB fill:#2196F3,color:#fff
    style WG fill:#FF9800,color:#fff
```

### 4.3 处理存储不平衡

芯片 **92 TOPS**，但总线仅 **34 GB/s**，差距巨大。

若每 MAC 都从片外 DRAM 读取新权重和数据，需要约 **184 TB/s** 带宽！

权重驻留使同一权重块可以连续处理多组输入。例如，固定一块权重并连续输入 256 个向量，每个权重就可复用 256 次；这一次数取决于输入组数，而不是由 256×256 阵列尺寸自动保证。输入还可沿行传递，在不同 PE 之间复用。配合片上缓冲，这些机制可减少片外数据读取。

---

## 5. 例题：2×2 脉动乘法

逐步跟踪 2×2 权重驻留阵列。

**权重 W：**
$$ W = \begin{bmatrix} 2 & 3 \\ 4 & 5 \end{bmatrix} $$

**输入向量 X：**
$$ X = \begin{bmatrix} 1 \\ 1 \end{bmatrix} $$

**步骤 1：按转置布局预加载权重**

数学矩阵 W 不变，但阵列各 PE 保存的是 Wᵀ：

$$ W^T = \begin{bmatrix} 2 & 4 \\ 3 & 5 \end{bmatrix} $$

- 第一物理行：$PE_{11}=W_{11}=2,\ PE_{12}=W_{21}=4$。
- 第二物理行：$PE_{21}=W_{12}=3,\ PE_{22}=W_{22}=5$。
- 第一列负责输出 $y_1$，第二列负责输出 $y_2$。

**步骤 2：错位输入**
- $x_1=1$ 在**周期 1**从左侧进入 $PE_{11}$，随后向右传到 $PE_{12}$。
- $x_2=1$ 在**周期 2**从左侧进入 $PE_{21}$，随后向右传到 $PE_{22}$。
- 上方边界输入部分和 0；权重始终留在各自 PE 内。

**步骤 3：跟踪周期**

| 周期 | 活动 PE | 本地权重 | 操作 | 周期结束的结果 |
|:------|:----------|:----------|:----------|:---------------------|
| 1 | $PE_{11}$ | $W_{11}=2$ | $x_1\times2+0=1\times2$ | 部分和 2，下一周期送到 $PE_{21}$ |
| 2 | $PE_{12}$ | $W_{21}=4$ | $x_1\times4+0=1\times4$ | 部分和 4，下一周期送到 $PE_{22}$ |
| 2 | $PE_{21}$ | $W_{12}=3$ | $x_2\times3+2=1\times3+2$ | **$y_1=5$，第一列输出** |
| 3 | $PE_{22}$ | $W_{22}=5$ | $x_2\times5+4=1\times5+4$ | **$y_2=9$，第二列输出** |

**结果检查：**
$$ Y = WX = \begin{bmatrix} 2 & 3 \\ 4 & 5 \end{bmatrix}\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}2\times1+3\times1\\4\times1+5\times1\end{bmatrix}=\begin{bmatrix}5\\9\end{bmatrix} $$

第一列从上到下累加 W 的第一行，得到 5；第二列累加 W 的第二行，得到 9。**数学上按行求点积，硬件中按列累加，所以先把 W 的每一行摆成阵列的一列。**

若不转置、直接把 W 原样放入该阵列，会得到 $W^TX=[6,8]^T$，那是另一个运算，并非本例要求的 $WX$。这里无需改变输入向右、部分和向下的数据流方向。

---

- **脉动阵列**让数据系统性流过网格，解决树形乘法器的布线与扇出问题。
- PE 只与最近邻通信，实现低能耗、高时钟速度。
- 输入必须充分**错位**，使操作数在正确周期到达同一 PE。
- **Google TPU v1**用 256×256 INT8 脉动阵列达到 92 TOPS 的高推理密度。
- 阵列如同存储带宽放大器；没有网格复用，向 65,536 MAC 供数在物理上无法实现。

---

## 练习题

### 题目 1：网格尺寸

> **背景**：为典型以 1024×1024 矩阵乘 1024×1 向量的全连接层设计脉动阵列。
>
> **任务**：
> - (a) 使用 256×256 阵列覆盖整个权重矩阵，需要多少块（遍次）？[1]
> - (b) 哪个维度决定累加深度？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 分块：
- 完整矩阵 1024×1024
- 每块 256×256
- (1024/256) × (1024/256) = 4 × 4 = **16 块**

**(b)** 累加深度：
- 权重驻留矩阵乘法中，向量长度决定累加深度。1024 长向量分成 4 个 256 元素块；底部累加器保存第一块结果，等待并加上下一个块，如此四次才完成点积。

</details>

### 题目 2：流水线延迟

> **背景**：N×N 阵列处理连续输入向量流 X。
>
> **任务**：
> - (a) 首个有效结果从 `PE(N,N)` 输出需要几周期？给出公式。[2]
> - (b) 1 GHz、128×128 网格的延迟是多少纳秒？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 公式：
- 数据从 `PE(1,1)` 传至 `PE(N,N)`
- 首个向量的第 N 个分量在周期 N 进入底行第一列，再向右经过 N−1 次传递，到达 `PE(N,N)`
- `PE(N,N)` 的首个完整结果在 **`2N - 1` 周期**结束时就绪；整个阵列的首个输出在底行第一列，于周期 N 结束时就绪

**(b)** 计算：
- N=128，延迟 2×128−1 = **255 周期**
- 1 GHz 每周期 1 ns，即 **255 ns**

</details>

---

修订说明：原文第 3、5 节混淆了数学权重与物理布局。本中文版已统一为 Y=WX、PE(r,c) 保存 W(c,r)，并同步修正逐周期示例、图示和代码。模拟逐周期传递相邻 PE 的输入与部分和，使用浮点数说明映射，不模拟真实芯片的定点溢出、饱和或存储停顿。转置布局由本章约定决定，不表示所有 TPU 实现都必须执行一次独立的转置操作。

[← 上一模块](../MODULE_3_NN_COMPUTATIONS/README.zh-CN.md) | [下一章：数据流分类 →](02_dataflow_taxonomies.zh-CN.md)

[English](01_systolic_arrays_tpu.md)
