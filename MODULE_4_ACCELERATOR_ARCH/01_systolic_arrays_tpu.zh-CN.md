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

标准 PE 有：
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
1. 预加载 W，`PE(i,j)` 保存 `W(i,j)`。
2. 输入需以**错位**形式送入，保证对齐。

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
        PE11 --> |"y₁ = x₁W₁₁"| PE21["PE₂₁(W₂₁)"]
        style PE11 fill:#4CAF50,color:#fff
        style X1 fill:#4CAF50,color:#fff
    end
```

**周期 1**：`x₁` 进入 `PE₁₁`，结果 `x₁W₁₁` 向下发送。

**周期 2**：
- `x₁` 向右到 `PE₁₂`
- 部分和 `x₁W₁₁` 到 `PE₂₁`
- **关键是** `x₂` 恰好也此时进入 `PE₂₁`
- `PE₂₁` 计算 `x₂W₂₁ + x₁W₁₁`

**周期 3**：
- `x₁` 向右到 `PE₁₃`
- `x₂` 向右到 `PE₂₂`
- `x₃` 进入 `PE₃₁`
- `PE₃₁` 计算 `x₃W₃₁ + (x₂W₂₁+x₁W₁₁)`，把完整和 `y₁` 送出阵列

计算 3×3 矩阵乘 3×3 矩阵，排空全部结果需要 **`3N - 2`** 周期。流水线填满后，可用 100% 硬件利用率处理大规模数据。

### 代码示例：模拟脉动数据错位

```python
import numpy as np

def systolic_matmul(W, X):
    """Simulate weight-stationary systolic array multiplication."""
    N = W.shape[0]
    # Output accumulator
    Y = np.zeros((N, X.shape[1]))
    
    # Total cycles needed: 2N - 1 for first result, then pipeline drains
    total_cycles = 2 * N - 1 + X.shape[1] - 1
    
    for cycle in range(total_cycles):
        for row in range(N):
            for col in range(N):
                # Skewing: input at row r arrives (r) cycles late
                # Output at col c drains (c) cycles late
                input_idx = cycle - row - col
                if 0 <= input_idx < X.shape[1]:
                    Y[row, input_idx] += W[row, col] * X[col, input_idx]
    return Y

# Test: 3x3 weight matrix, 3x1 input vector
W = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = np.array([[1], [2], [3]])
print("Systolic result:", systolic_matmul(W, X).flatten())
print("NumPy verify:  ", (W @ X).flatten())
# Both output: [14. 32. 50.]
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

由于采用大型脉动阵列，激活流过权重时，每个权重系统性复用 256 次。这一复用率使需求降至现实可承受范围，其余压力由 24 MB SRAM 缓冲。

---

## 5. 例题：2×2 脉动乘法

逐步跟踪 2×2 权重驻留阵列。

**权重 W：**
$$ W = \begin{bmatrix} 2 & 3 \\ 4 & 5 \end{bmatrix} $$

**输入向量 X：**
$$ X = \begin{bmatrix} 1 \\ 1 \end{bmatrix} $$

**步骤 1：预加载权重**
- $PE_{11}=2, PE_{12}=3$
- $PE_{21}=4, PE_{22}=5$

**步骤 2：错位输入**
- $x_1=1$ 在**周期 1**进入 $PE_{11}$。
- $x_2=1$ 在**周期 2**进入 $PE_{21}$，延迟 1 周期。

**步骤 3：跟踪周期**

| 周期 | 活动 PE | 操作 | 局部和（$Y_{out}$） |
|:------|:----------|:----------|:---------------------|
| 1 | $PE_{11}$ | $1\times2+0$ | $2$，向下移动 |
| 2 | $PE_{12}$ | $1\times3+0$ | $3$，向右移动 |
| 2 | $PE_{21}$ | $1\times4+2$ | **$6$**，输出 $y_1$ |
| 3 | $PE_{22}$ | $1\times5+3$ | **$8$**，输出 $y_2$ |

**结果检查：**
$$ \begin{bmatrix} 2 & 3 \\ 4 & 5 \end{bmatrix}\times\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}(2)(1)+(3)(1)\\(4)(1)+(5)(1)\end{bmatrix}=\begin{bmatrix}5\\9\end{bmatrix} $$

*等等！*为什么得到 6 和 8？
权重驻留阵列中，部分和**垂直**移动，输入**水平**移动。
在上述跟踪中：
- 首个输出实际应为 $y_1=(W_{11}x_1+W_{12}x_2)=5$。
- 跟踪表却为 $y_1=(W_{11}x_1+W_{21}x_2)$。这是脉动映射常见混淆：网格的物理朝向（行或列驻留）决定输入位置。
- Google TPU v1 输入从左侧按行进入，部分和按列向下移动。原文据此称 $PE_{11}$、$PE_{12}$ 计算权重第一行的部分结果。

**原文所谓正确 TPU 映射：**
- **周期 1**：$x_1=1$ 进入 $PE_{11}$，结果 2 下移至 $PE_{21}$。
- **周期 2**：$x_2=1$ 进入 $PE_{12}$，结果 3 下移至 $PE_{22}$。
- **周期 2**：从 $PE_{11}$ 传来的 $x_1=1$ 进入 $PE_{12}$？不，WS 中 $x_1$ 向右撞上下一列！
- 完整和 $y_1=x_1W_{11}+x_2W_{12}$，在输入 x 向量时实际上应在 TPU 第一列累加。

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
- 水平 N 步、垂直 N 步，但 `PE(1,1)` 在周期 1 工作
- 首个完整元素延迟 **`2N - 1` 周期**

**(b)** 计算：
- N=128，延迟 2×128−1 = **255 周期**
- 1 GHz 每周期 1 ns，即 **255 ns**

</details>

---

译注：原文第 3、5 节存在权重朝向和矩阵转置混淆。“正确 TPU 映射”段也未消除矛盾，此处完整保留其论述供对照。若输入沿行向右、部分和沿列向下，且 PE(i,j) 直接存 W(i,j)，输出是 W 的列点积，即 $W^T x$；要计算 $Wx$，应转置权重的物理摆放或改变流向。示例中的 [6,8] 正是 $W^T[1,1]^T$，而 [5,9] 才是 $W[1,1]^T$。周期公式依赖具体映射、输入长度与计时约定；代码是累加式数学模拟，未逐寄存器模拟数据流。带宽换算亦需统一一次 MAC 算两次操作的口径。

[← 上一模块](../MODULE_3_NN_COMPUTATIONS/README.zh-CN.md) | [下一章：数据流分类 →](02_dataflow_taxonomies.zh-CN.md)

[English](01_systolic_arrays_tpu.md)
