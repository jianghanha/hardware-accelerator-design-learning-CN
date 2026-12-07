# 控制通路与数据通路：每个电路的两个部分

> **学习目标**
> - 将任意算法分为控制通路（决策）与数据通路（计算）
> - 设计有限状态机（FSM），安排硬件操作顺序
> - 理解可综合性约束：为什么 `while` 循环不能综合
> - 以 GCD 算法为例构建完整硬件系统
> - 将控制/数据通路模式用于任意算法到硬件的转换

---

## 1. 核心思想：每个硬件系统都有两个部分

任意算法转为硬件时，电路自然分为两个不同部分：

```mermaid
flowchart LR
    subgraph CP["🎮 Control Path"]
        FSM["Finite State<br/>Machine"]
        DEC["Decisions<br/>(Branch/Loop)"]
    end
    
    subgraph DP["⚙️ Data Path"]
        ALU["Arithmetic Units<br/>(+, -, ×, ÷)"]
        CMP["Comparators<br/>(>, <, ==)"]
        REG["Registers<br/>(Storage)"]
        MUX["Multiplexers<br/>(Routing)"]
    end
    
    CP -->|"Control<br/>Signals"| DP
    DP -->|"Status<br/>Flags"| CP
    
    style CP fill:#FF9800,color:#fff
    style DP fill:#2196F3,color:#fff
```

| 方面 | 控制通路 | 数据通路 |
|:---|:---|:---|
| **作用** | 决策、安排操作顺序 | 对数据执行计算 |
| **软件类比** | `if`、`else`、`for`、状态转移 | `x = a + b`、`y = x * c` |
| **硬件组件** | FSM、译码器、选择信号 | 加法器、乘法器、寄存器、MUX |
| **驱动内容** | MUX 选择线、寄存器使能 | 实际数据值 |

> **类比**：想象管弦乐队。**指挥**（控制通路）决定各声部何时演奏、速度多快；**乐手**（数据通路）实际奏出音乐。二者缺一不可。

---

## 2. 可综合性：什么能变为硬件？

设计电路前，必须理解一个基本约束：**只有确定性的代码才能综合为硬件**。

### 2.1 可综合性规则

硬件综合工具将高级代码变为固定电路。电路结构（门、连线和寄存器的数量）必须在**编译时**确定，而非运行时。

| 结构 | 可综合？ | 原因 |
|:---|:---|:---|
| `for(i=0; i<10; i++)` | ✅ 是 | 编译器知道恰好 10 次迭代，可展开为 10 份 |
| `for(i=0; i<N; i++)`，N 为常数 | ✅ 是 | 编译时已知 N |
| `while(a != b)` | ❌ 否 | 无法预测迭代次数，无法确定电路规模 |
| `for(i=0; i<a; i++)`，`a` 为变量 | ❌ 否 | 同样，循环次数依赖运行时数据 |
| `if(x > y)` | ✅ 是 | 两个分支同时存在于硬件中 |

### 2.2 为什么 `while` 循环是“反派”

考虑 GCD 算法：

```c
// This code is NOT synthesizable!
int gcd(int a, int b) {
    while (a != b) {        // How many times? Unknown!
        if (a > b)
            a = a - b;
        else
            b = b - a;
    }
    return a;
}
```

**问题**：对 `gcd(15, 6)`，原文称循环运行 4 次；对 `gcd(1000, 3)`，可能运行数百次。循环次数**依赖数据**，硬件编译器无法据此确定电路规模。

### 2.3 `for` 循环如何综合

当 `for` 循环迭代次数已知，编译器把它**展开**成并行硬件：

```c
// This IS synthesizable!
int dot_product(int a[4], int b[4]) {
    int sum = 0;
    for (int i = 0; i < 4; i++) {  // Exactly 4 iterations
        sum += a[i] * b[i];
    }
    return sum;
}
```

编译器生成四个乘法器与一棵加法树，全部同时工作：

```mermaid
flowchart TD
    subgraph Multiply["⚡ Parallel Multiplications"]
        M0["a[0] × b[0]"]
        M1["a[1] × b[1]"]
        M2["a[2] × b[2]"]
        M3["a[3] × b[3]"]
    end
    
    M0 & M1 --> A1["+"]
    M2 & M3 --> A2["+"]
    A1 & A2 --> A3["+"]
    A3 --> SUM["Sum"]
    
    style SUM fill:#4CAF50,color:#fff
```

> **关键认识**：软件中的 `for` 与 `while` 都重复执行代码；硬件中却有根本区别。确定次数的 `for` 循环可变为并行硬件，数据相关的 `while` 则需要状态机处理未知迭代次数。

### 2.4 `if-else` 如何变为硬件

与循环不同，`if-else` 总能综合，因为**两个分支同时构建于硬件中**。多路选择器决定使用哪个结果：

```mermaid
flowchart TD
    X["x"] & Y["y"] --> SUB_AB["x - y"]
    X & Y --> SUB_BA["y - x"]
    X & Y --> CMP["x > y?"]
    
    SUB_AB --> MUX["🔀 MUX"]
    SUB_BA --> MUX
    CMP -->|"select"| MUX
    MUX --> RESULT["Result"]
    
    style CMP fill:#FF9800,color:#fff
    style RESULT fill:#4CAF50,color:#fff
```

每周期都计算 `x - y` 与 `y - x`，比较结果控制 MUX 选出正确输出。因此原文称**硬件中的分支是“免费”的**：两条路径都物理存在，MUX 只需选一条。

---

## 3. FSM：硬件的决策者

**有限状态机（FSM）**是经过固定状态集合、在各状态根据输入条件决策的控制器。它是处理硬件中数据相关控制流的标准方式，也能处理前述有问题的 `while` 循环。

### 3.1 FSM 结构

每个 FSM 包含：
- 有限的**状态**集合（S₀、S₁、S₂……）
- 状态间的**转移**（由条件驱动）
- 各状态的**输出**（发往数据通路的控制信号）

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> S1: start = 1
    S1 --> S2: condition_met
    S1 --> S1: not_done
    S2 --> DONE: complete
    DONE --> IDLE: reset
```

### 3.2 GCD 算法的 FSM

`while(a != b)` 变为在状态间循环、直到满足条件的 FSM：

```mermaid
stateDiagram-v2
    [*] --> S0_READ
    S0_READ --> S1_COMPARE: inputs loaded
    S1_COMPARE --> S2_SUBTRACT: a ≠ b
    S1_COMPARE --> S3_DONE: a == b
    S2_SUBTRACT --> S1_COMPARE: subtraction complete
    S3_DONE --> S0_READ: new inputs
    
    note right of S0_READ: Load a, b into registers
    note right of S1_COMPARE: Compare a and b
    note right of S2_SUBTRACT: if a>b: a=a-b; else: b=b-a
    note right of S3_DONE: Output result (a or b)
```

**状态操作与控制信号**：

| 状态 | 操作 | MUX 选择 | 寄存器使能 | 输出 |
|:---|:---|:---|:---|:---|
| **S0：READ** | 外部输入载入寄存器 | 选择 0（外部） | 两者使能 | — |
| **S1：COMPARE** | 比较寄存器值 | — | — | 状态标志送往 FSM |
| **S2：SUBTRACT** | 计算 a−b 或 b−a，更新寄存器 | 选择 1（反馈） | 使能一个 | — |
| **S3：DONE** | 输出 GCD 结果 | — | — | 输出有效信号 |

FSM 按 S1→S2→S1→S2→……转移，直到比较器报告 `a == b`，再进入 S3。

---

## 4. 例题：完整 GCD 硬件设计

下面逐步构建完整的 GCD 硬件。

### 4.1 算法

```python
def gcd_algorithm(a: int, b: int) -> int:
    """Euclid's GCD algorithm — what we want to implement in hardware."""
    steps = 0
    print(f"Computing GCD({a}, {b})")
    while a != b:
        if a > b:
            a = a - b
        else:
            b = b - a
        steps += 1
        print(f"  Step {steps}: a={a}, b={b}")
    print(f"  Result: GCD = {a} (took {steps} iterations)")
    return a

gcd_algorithm(15, 6)
# Computing GCD(15, 6)
#   Step 1: a=9, b=6
#   Step 2: a=3, b=6
#   Step 3: a=3, b=3
#   Result: GCD = 3 (took 3 iterations)
```

### 4.2 区分控制操作与数据操作

| 代码 | 控制还是数据？ | 硬件构件 |
|:---|:---|:---|
| `while a != b` | 控制（循环决策） | 比较器 + FSM |
| `if a > b` | 控制（分支决策） | 比较器 + FSM |
| `a = a - b` | 数据（计算） | 减法器 + 寄存器 |
| `b = b - a` | 数据（计算） | 减法器 + 寄存器 |
| `return a` | 控制（输出使能） | FSM + 有效信号 |

### 4.3 完整数据通路

```mermaid
flowchart TD
    subgraph Inputs["📥 External Inputs"]
        EXT_A["Input A"]
        EXT_B["Input B"]
    end
    
    subgraph DataPath["⚙️ Data Path"]
        MUX_A["🔀 MUX A"]
        MUX_B["🔀 MUX B"]
        REG_A["📦 Register A"]
        REG_B["📦 Register B"]
        SUB1["A − B"]
        SUB2["B − A"]
        CMP_EQ["A == B?"]
        CMP_GT["A > B?"]
    end
    
    EXT_A --> MUX_A
    SUB1 --> MUX_A
    MUX_A --> REG_A
    
    EXT_B --> MUX_B
    SUB2 --> MUX_B
    MUX_B --> REG_B
    
    REG_A --> SUB1 & SUB2 & CMP_EQ & CMP_GT
    REG_B --> SUB1 & SUB2 & CMP_EQ & CMP_GT
    
    CMP_EQ -->|"status"| FSM["🎮 FSM"]
    CMP_GT -->|"status"| FSM
    FSM -->|"mux_sel"| MUX_A & MUX_B
    FSM -->|"reg_en"| REG_A & REG_B
    
    REG_A --> OUT["📤 GCD Output"]
    
    style FSM fill:#FF9800,color:#fff
    style OUT fill:#4CAF50,color:#fff
```

**关键设计决策**：
- **两个多路选择器**（MUX A、MUX B）：寄存器可在首周期装载外部输入，后续周期装载减法器输出
- **两个减法器**（A−B、B−A）：同时计算，FSM 通过控制更新哪个寄存器来选择结果
- **两个比较器**：相等比较器产生完成信号，大小比较器决定采用哪次减法
- **寄存器复用**：A、B 同时保存初始输入和中间结果，MUX 在来源间切换

### 4.4 逐周期执行

对于 GCD(15, 6)：

| 周期 | 状态 | 寄存器 A | 寄存器 B | A−B | B−A | A>B？ | A==B？ | 操作 |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| 0 | READ | **15** | **6** | — | — | — | — | 装载输入 |
| 1 | COMPARE | 15 | 6 | 9 | — | 是 | 否 | 检查：不相等 |
| 2 | SUBTRACT | **9** | 6 | — | — | — | — | A = A − B |
| 3 | COMPARE | 9 | 6 | 3 | — | 是 | 否 | 检查：不相等 |
| 4 | SUBTRACT | **3** | 6 | — | — | — | — | A = A − B |
| 5 | COMPARE | 3 | 6 | — | 3 | 否 | 否 | 检查：不相等 |
| 6 | SUBTRACT | 3 | **3** | — | — | — | — | B = B − A |
| 7 | COMPARE | 3 | 3 | — | — | — | **是** | 相等！→ DONE |
| 8 | DONE | 3 | 3 | — | — | — | — | 输出：GCD = 3 |

**总延迟**：此输入下为 8 个周期。不同输入需要不同周期数，这是数据相关 `while` 循环的固有特征，FSM 能自然处理。

---

## 5. 仿真与综合的陷阱

许多工程师会在这一点上出错：

```c
// This code will SIMULATE correctly in a testbench
// But it CANNOT be converted to a physical circuit!
while (a != b) {
    if (a > b) a = a - b;
    else b = b - a;
}
```

- **仿真**（在软件模拟器中运行代码）正常：模拟器像普通编程语言一样，一直执行到条件满足
- **综合**（变为物理逻辑门和连线）失败：综合工具无法确定要创建多少份循环体硬件

这种区别是硬件设计中最常见的困惑之一：

| 方面 | 仿真 | 综合 |
|:---|:---|:---|
| **环境** | 软件工具 | 硬件编译器 |
| **执行模型** | 像软件一样顺序执行 | 并行的物理逻辑门 |
| **动态循环** | 正常工作 | 不能综合 |
| **目的** | 验证正确性 | 生成物理电路 |
| **类比** | 在电子游戏中试驾汽车设计 | 真正造出汽车 |

> **经验法则**：代码仿真正常但综合失败时，检查数据相关循环或动态内存分配，它们通常是问题来源。

---

## 6. 推广这一模式

控制通路/数据通路分解适用于**每一种**算法到硬件的转换：

```mermaid
flowchart TD
    A["1️⃣ Write the algorithm<br/>in software"] --> B["2️⃣ Identify all<br/>data operations"]
    B --> C["3️⃣ Identify all<br/>control decisions"]
    C --> D["4️⃣ Build data path<br/>(adders, MUXes, registers)"]
    D --> E["5️⃣ Design FSM<br/>for control path"]
    E --> F["6️⃣ Connect control<br/>signals to data path"]
    F --> G["7️⃣ Verify:<br/>simulate → synthesize"]
    
    style A fill:#FF9800,color:#fff
    style D fill:#2196F3,color:#fff
    style E fill:#FF9800,color:#fff
    style G fill:#4CAF50,color:#fff
```

同一模式适用于：
- 决策树分类器（模块 1 第 3 章）
- K-Means 距离计算
- 线性回归推理
- CNN 卷积层
- Transformer 注意力模块

---

## 核心要点

- 每个硬件电路都可分为**控制通路**（决策、排序）与**数据通路**（计算、存储）
- **FSM** 是实现控制通路的标准方式，可处理无法展开的数据相关流程
- `while` 循环因编译时不知道次数而**不可综合**；固定边界的 `for` 循环**可综合**，并可展开为并行硬件
- 硬件 `if-else` 意味着**两分支物理存在**，由 MUX 选择结果
- **仿真 ≠ 综合**：含不确定结构的代码可能仿真正确但综合失败
- 控制/数据通路模式是**通用的**，适用于所有算法到硬件的转换

---

## 练习题

### 题目 1：识别控制与数据通路

> **背景**：*CryptoChip Labs* 希望把以下用于 RSA 加密的模幂算法实现为硬件：
>
> ```
> function mod_exp(base, exp, mod):
>     result = 1
>     for i = 0 to 31:          // 32-bit exponent
>         result = (result * result) % mod
>         if exp[i] == 1:
>             result = (result * base) % mod
>     return result
> ```
>
> **任务**：
> - (a) 列出全部数据通路操作及相应硬件构件。[3]
> - (b) 列出全部控制通路决策，并描述 FSM 状态。[2]
> - (c) 该算法按当前写法能综合吗？说明理由。[1]

<details>
<summary><b>解答</b></summary>

**(a)** 数据通路操作：

| 操作 | 硬件构件 | 数量 |
|:---|:---|:---|
| `result * result` | 乘法器 | 1 个（复用）或 2 个（并行） |
| `result * base` | 乘法器 | 1 个（与前者共享） |
| `% mod`（取模） | 除法器或模约减单元 | 1 个 |
| `result = 1`（初始化） | 可装载寄存器 | 1 个 |
| `exp[i]`（提取位） | 移位寄存器或位选择器 | 1 个 |

最小数据通路：1 个乘法器、1 个模约减单元、分别保存 `result` 和 `base` 的寄存器、保存 `exp` 的移位寄存器，以及路由 MUX。

**(b)** 控制通路 FSM：

| 状态 | 操作 | 转移 |
|:---|:---|:---|
| **INIT** | 将 `base`、`exp`、`mod` 装入寄存器，设置 `result = 1` | → SQUARE |
| **SQUARE** | 计算 `result = (result × result) % mod` | → CHECK_BIT |
| **CHECK_BIT** | 检查当前指数位是否为 1 | 位为 1 → MULTIPLY；否则 → NEXT_BIT |
| **MULTIPLY** | 计算 `result = (result × base) % mod` | → NEXT_BIT |
| **NEXT_BIT** | 移位指数，递增计数器 | 计数器 < 32 → SQUARE；否则 → DONE |
| **DONE** | 输出结果，置有效信号 | → INIT |

**(c)** **可以综合。**`for` 恰好迭代 32 次，指数固定为 32 位，因此编译时已知。`if` 是简单条件分支，乘法或跳过两路径可通过 MUX 实现，没有数据相关循环次数。

</details>

### 题目 2：排序网络的 FSM 设计

> **背景**：*DataSort ASIC* 需在硬件中对两个 8 位数 A、B 排序，始终输出 `MIN` 与 `MAX`。
>
> **任务**：
> - (a) 设计数据通路，列出全部组件。[2]
> - (b) 需要多少周期？是否需要 FSM？[1]
> - (c) 扩展为三个数 A、B、C 排序，需要多少个比较交换级？[2]

<details>
<summary><b>解答</b></summary>

**(a)** 两数排序的数据通路：
- **1 个比较器**：A > B？
- **2 个 2:1 MUX**：MUX_MIN 在 A > B 时输出 B，否则输出 A；MUX_MAX 在 A > B 时输出 A，否则输出 B
- **2 个寄存器**：保存输出

```
Comparator: A > B? → select signal
MUX_MIN: select = 0 → A, select = 1 → B
MUX_MAX: select = 0 → B, select = 1 → A
```

**(b)** **1 个周期**：比较和 MUX 选择以组合逻辑方式在单周期完成。**无需 FSM**，核心是没有操作排序或状态的纯组合电路。

**(c)** 三数排序需要**排序网络**：
- **第 1 级**：比较交换 A、B，获得 min₁、max₁
- **第 2 级**：比较交换 max₁、C，获得中间结果
- **第 3 级**：比较交换 min₁ 与第 2 级的较小值，得到最终顺序

最少 **3 个比较交换级**，每级包含 1 个比较器与 2 个 MUX。

这称为 **3 元素排序网络**。流水化时需 3 周期；完全组合、各级在同一周期时需 1 周期。

</details>

### 题目 3：寻找仿真与综合的问题

> **背景**：*AccelTech* 的初级工程师为移动平均滤波器编写以下类 C 代码，称它“仿真完全正常”：
>
> ```c
> float moving_average(float* data, int length) {
>     float sum = 0;
>     int i = 0;
>     while (i < length) {   // Line A
>         sum += data[i];     // Line B
>         i++;
>     }
>     return sum / length;    // Line C
> }
> ```
>
> **任务**：
> - (a) 能否综合？识别所有问题结构并说明原因。[2]
> - (b) 改写为可综合代码，假设最大输入长度为 256。[2]
> - (c) 相对原始意图，改写版本的硬件成本是什么？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 有问题的结构：
1. **`while (i < length)`**：`length` 是运行时参数，编译时不知道循环次数，**不可综合**
2. **`float* data`（动态长度指针）**：动态大小数组的指针不可综合，硬件需要固定存储接口
3. **`sum / length`**：变量除法的硬件昂贵而复杂，但使用除法器在技术上可综合

虽然仿真可正常作为软件运行，综合工具却无法确定电路规模。

**(b)** 可综合版本：

```c
#define MAX_LENGTH 256  // Fixed maximum

float moving_average(float data[MAX_LENGTH], int length) {
    float sum = 0;
    for (int i = 0; i < MAX_LENGTH; i++) {  // Fixed bound
        if (i < length) {                    // Conditional add
            sum += data[i];
        }
    }
    // Division by constant reciprocal (precomputed LUT)
    return sum * reciprocal_lut[length];
}
```

改动如下：
- `while` 换为固定上界 `MAX_LENGTH` 的 `for`
- 使用动态条件 `if (i < length)`，由 MUX 选择相加还是保持，因而可综合
- 将除法替换为与查找表中预计算倒数的乘法

**(c)** 硬件成本：
- 改写版本始终实例化 **256 次迭代**的硬件（加法器），即使实际输入更短
- 输入少于 256 时，许多加法器执行不必要的加零
- 这就是可综合性的代价：**按最坏情况分配资源**
- 优化：采用树形加法器，log₂ 256 = 8 层，无论长度如何都保持 8 周期延迟

</details>

---

译注：原文关于综合的说法过于绝对。许多 HLS 工具支持把动态循环调度为复用硬件的 FSM；固定 `for` 也并非必然完全展开。是否可综合取决于工具、接口、上下界及调度限制。MUX 有面积、功耗和延迟，分支并不真正免费。GCD(15,6) 实际执行 3 次减法，前文的 4 次与代码示例不一致；减法版还需正整数输入或额外处理零值。倒数表需有效索引及非零长度。模幂伪代码还必须明确指数位遍历方向。

[English](02_control_and_data_paths.md)
