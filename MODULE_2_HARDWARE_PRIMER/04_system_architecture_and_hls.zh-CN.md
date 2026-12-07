# 系统架构与高层次综合

> **学习目标**
> - 理解 AI 加速器的完整系统架构：计算、存储层次和互连
> - 区分片上（快）与片外（慢）通信
> - 学习高层次综合（HLS）基础：编写可转为硬件的 C/C++
> - 理解 FPGA 实现是定制 ASIC 的原型验证途径
> - 掌握系统级关键组件：DDR、AXI、BRAM、FIFO

---

## 1. 完整图景：加速器系统架构

真实 AI 加速器远不止算术单元，而是计算、存储、控制与通信共同工作的完整**系统**：

```mermaid
flowchart TD
    subgraph External["🌐 External World"]
        HOST["Host CPU<br/>(Python, PyTorch)"]
        DDR["DDR DRAM<br/>(GB of storage)"]
    end
    
    subgraph Chip["🔲 Accelerator Chip"]
        MC["Memory<br/>Controller"]
        AXI["AXI<br/>Interconnect"]
        
        subgraph Compute["⚙️ Compute Engine"]
            DISP["Data<br/>Dispatcher"]
            BRAM1["BRAM<br/>(Buffer)"]
            CORE["Compute Core<br/>(MAC Array)"]
            BRAM2["BRAM<br/>(Buffer)"]
            PROJ["Output<br/>Collector"]
        end
        
        FIFO["FIFO<br/>(Queue)"]
    end
    
    HOST -->|"PCIe / USB"| MC
    DDR <-->|"Memory Bus<br/>~50 GB/s"| MC
    MC <--> AXI
    AXI --> DISP
    DISP --> BRAM1
    BRAM1 --> CORE
    CORE --> BRAM2
    BRAM2 --> PROJ
    PROJ --> FIFO
    FIFO --> AXI
    DISP --> BRAM2
    
    style CORE fill:#F44336,color:#fff
    style DDR fill:#9E9E9E,color:#fff
    style AXI fill:#FF9800,color:#fff
```

### 1.1 组件职责

| 组件 | 功能 | 软件类比 |
|:---|:---|:---|
| **DDR DRAM** | 保存大型数据集、模型权重 | 硬盘/主存 |
| **存储控制器** | 管理 DDR 读写请求 | 操作系统内存管理器 |
| **AXI 互连** | 在片上模块之间路由数据 | 系统总线/网络交换机 |
| **数据分发器** | 将原始数据格式化成计算核需要的块/包 | 数据加载器/预处理器 |
| **BRAM（块 RAM）** | 快速片上缓冲（约 1 周期访问） | L1/L2 缓存 |
| **计算核** | 实际执行数学计算的 MAC 阵列 | GPU 核心 |
| **FIFO（先进先出）** | 管理各级数据流的队列 | 操作系统管道/消息队列 |
| **输出收集器** | 收集并格式化待返回的结果 | 后处理器 |

### 1.2 速度差距：片上与片外

加速器设计最重要的认识，是片上与片外通信之间**巨大的速度差异**：

```mermaid
flowchart LR
    subgraph OnChip["🟢 On-Chip (Fast)"]
        R["Register<br/>~0.5 ns"]
        S["SRAM/BRAM<br/>~1-2 ns"]
    end
    
    subgraph OffChip["🔴 Off-Chip (Slow)"]
        D["DDR DRAM<br/>~50-100 ns"]
        H["HBM<br/>~10-20 ns"]
    end
    
    R -->|"~1 cycle"| S
    S -->|"50-100× slower"| D
    
    style OnChip fill:#4CAF50,color:#fff
    style OffChip fill:#F44336,color:#fff
```

| 访问对象 | 延迟 | 带宽 | 每次访问能耗 |
|:---|:---|:---|:---|
| 寄存器 | 0.5 ns | — | ~1 pJ |
| 片上 SRAM | 1～2 ns | ~TB/s | ~5 pJ |
| 片外 DDR | 50～100 ns | ~50 GB/s | ~640 pJ |
| 片外 HBM | 10～20 ns | ~1 TB/s | ~100 pJ |

> **访问 DDR 的能耗是 SRAM 的约 100 倍。**因此架构师极力减少片外存储传输，这不仅关乎速度，也关乎功耗。

### 1.3 为什么这对 AI 很重要

考虑加载一个神经网络层的 512×256 = 131,072 个 FP32 权重：

- **总数据**：131,072 × 4 字节 = 512 KB
- **从 50 GB/s DDR 读取**：512 KB / 50 GB/s ≈ **10 μs**
- **从片上 SRAM 读取**：512 KB / 1 TB/s ≈ **0.5 μs**

计算本身可能只要 1 μs，数据加载却慢 10 倍！

> **设计原则**：最佳加速器的计算核**永不等待数据**。这需要精心组织搬运：在计算当前块时预加载下一块，称为**双缓冲**。

---

## 2. 系统关键组件详解

### 2.1 AXI：通用互连

**AXI（Advanced eXtensible Interface，高级可扩展接口）**是连接芯片内部模块的标准协议，几乎用于所有现代 SoC（片上系统），包括智能手机。

```mermaid
flowchart LR
    M1["Master 1<br/>(CPU)"] --> AXI["🔀 AXI<br/>Interconnect"]
    M2["Master 2<br/>(DMA)"] --> AXI
    AXI --> S1["Slave 1<br/>(BRAM)"]
    AXI --> S2["Slave 2<br/>(Compute)"]
    AXI --> S3["Slave 3<br/>(DDR Ctrl)"]
    
    style AXI fill:#FF9800,color:#fff
```

**关键特征**：
- **读写通道**独立运行（全双工）
- **突发传输**：一次请求传输多个数据字
- **握手协议**：`valid` 和 `ready` 保证数据不丢失
- **灵活寻址**：任意主设备可访问任意从设备

> **为什么要关注**：AXI 定义计算核如何与存储器及主机 CPU 通信，是片上世界的“USB”。

### 2.2 BRAM：快速片上存储

**块 RAM（BRAM）**是 FPGA 提供的固定大小快速存储，充当计算核的本地缓存。

| 属性 | BRAM | DDR DRAM |
|:---|:---|:---|
| 访问时间 | 1 周期 | 50～100+ 周期 |
| 位置 | 片上 | 片外 |
| 典型总容量 | 1～10 MB | 4～64 GB |
| 每次访问功耗 | 很低 | 高 100 倍 |
| 用途 | 缓冲数据块/权重 | 保存整个模型 |

**设计模式**：将一块数据从 DDR 载入 BRAM，用 MAC 阵列处理，再加载下一块，以隐藏 DDR 延迟并使计算核保持忙碌。

### 2.3 FIFO：数据队列

**FIFO（先进先出）**缓冲区是解耦生产者与消费者的队列：

```mermaid
flowchart LR
    PROD["Producer<br/>(Compute Core)"] -->|"write"| FIFO["📦 FIFO<br/>(depth = 16)"]
    FIFO -->|"read"| CONS["Consumer<br/>(Output Stage)"]
    
    style FIFO fill:#9C27B0,color:#fff
```

**FIFO 必不可少的原因**：流水线各级可能速度不同。生产者可能突发地产生结果，而消费者匀速处理，FIFO 可吸收这种速率差异。

---

## 3. 实现路径：FPGA 与 ASIC

将硬件设计变成实体芯片有两条路径：

```mermaid
flowchart TD
    ALGO["🧮 Algorithm<br/>(Python)"] --> HLS["📝 C/C++ Code<br/>(Synthesizable)"]
    HLS --> RTL["⚙️ RTL<br/>(Verilog/VHDL)"]
    
    RTL --> FPGA["🔧 FPGA<br/>Path"]
    RTL --> ASIC["🏭 ASIC<br/>Path"]
    
    FPGA --> BIT["Bitstream<br/>(Reconfigurable)"]
    ASIC --> GDS["Layout<br/>(Tape-out)"]
    
    BIT --> PROTO["🧪 Prototype<br/>(Days, ~500 USD)"]
    GDS --> FAB["🏭 Fabrication<br/>(Months, 1M+ USD)"]
    
    style FPGA fill:#2196F3,color:#fff
    style ASIC fill:#9C27B0,color:#fff
    style PROTO fill:#4CAF50,color:#fff
    style FAB fill:#FF9800,color:#fff
```

| 方面 | FPGA | ASIC |
|:---|:---|:---|
| **定义** | 含可编程逻辑块的可重配置芯片 | 定制制造的芯片 |
| **原型成本** | 约 500～20,000 美元（购买板卡） | 100 万～1 亿美元以上（掩模与制造） |
| **部署时间** | 数小时至数天 | 6～18 个月 |
| **性能** | 良好，通常 200～500 MHz | 优秀，1～3 GHz |
| **能效** | 中等 | 最佳，可定制功耗优化 |
| **可重配置** | ✅ 可为不同设计重新编程 | ❌ 制造后固定 |
| **产量经济性** | 少于 10,000 台更有利 | 超过 100,000 台更有利 |
| **用途** | 原型、低产量、边缘设备 | 智能手机、数据中心、大众市场 |

> **典型流程**：设计加速器 → FPGA 验证 → 性能与市场证明值得投入 → ASIC 流片

### 公司及其路径

| 公司 | 产品 | 路径 |
|:---|:---|:---|
| Google | TPU | 定制 ASIC |
| Nvidia | GPU（A100、H100） | 定制 ASIC |
| Intel | Stratix FPGA | FPGA（作为产品销售） |
| Xilinx（AMD） | Versal、Alveo | FPGA（作为产品销售） |
| Groq | LPU | 定制 ASIC |
| 初创公司 | 各类 AI 芯片 | FPGA 原型 → ASIC 量产 |

---

## 4. 高层次综合（HLS）：从 C++ 到硬件

**高层次综合**是一种编译技术，把 C/C++ 直接转换为硬件 RTL，无需手写 Verilog 或 VHDL。

### 4.1 HLS 的愿景

```mermaid
flowchart LR
    C["💻 C/C++ Code<br/>(with HLS pragmas)"] --> HLS["🔄 HLS Compiler<br/>(Vivado HLS / Vitis)"]
    HLS --> RTL["⚙️ Generated RTL<br/>(Verilog)"]
    RTL --> SYN["📐 Synthesis<br/>& Place-Route"]
    SYN --> BIT["🔧 FPGA Bitstream<br/>or ASIC Layout"]
    
    style HLS fill:#FF9800,color:#fff
```

### 4.2 HLS 约束（可综合 C++）

并非所有 C++ 都兼容 HLS。主要约束如下：

| 允许 ✅ | 不允许 ❌ |
|:---|:---|
| 固定大小数组 | 动态内存（`malloc`、`new`） |
| 固定边界 `for` | 数据相关条件的 `while` |
| 算术运算（+、-、×、/） | 标准库函数（`math.h`） |
| `if-else`（变为 MUX） | 递归 |
| 结构体与简单类 | 指向动态内存的指针 |
| 优化用 `#pragma` 指令 | 系统调用（`printf`、文件 I/O） |

### 4.3 HLS pragma：指导硬件生成

HLS 编译器使用 **pragma 编译指令**控制 C++ 如何映射为硬件：

```cpp
// HLS-compatible dot product
void dot_product(float a[64], float b[64], float *result) {
    #pragma HLS INTERFACE s_axilite port=return
    #pragma HLS INTERFACE m_axi port=a
    #pragma HLS INTERFACE m_axi port=b
    
    float sum = 0;
    
    DOT_LOOP:
    for (int i = 0; i < 64; i++) {
        #pragma HLS UNROLL factor=8    // Unroll 8× → 8 parallel multipliers
        #pragma HLS PIPELINE II=1      // Pipeline: 1 result per cycle
        sum += a[i] * b[i];
    }
    
    *result = sum;
}
```

| pragma | 效果 | 硬件影响 |
|:---|:---|:---|
| `#pragma HLS UNROLL factor=8` | 循环体复制 8 份 | 8 个并行乘法器 |
| `#pragma HLS PIPELINE II=1` | 启动间隔为 1 的流水线 | 每周期接受新输入 |
| `#pragma HLS INTERFACE m_axi` | 经 AXI 存储接口连接端口 | 生成 AXI 主端口 |
| `#pragma HLS ARRAY_PARTITION` | 将数组拆至多个 BRAM | 并行存储访问 |

### 4.4 示例：HLS 与手写 RTL

对于简单设计，HLS 可以接近最优结果：

```python
# Python representation of what HLS generates for the dot product

def hls_dot_product_simulation():
    """Simulating what the HLS-generated hardware does."""
    a = [0.5, -0.3, 0.8, 0.1, -0.6, 0.2, 0.7, -0.4]
    b = [1.2,  3.4, 0.7, 2.1,  0.9, 1.5, 0.3,  2.8]
    
    # HLS with UNROLL factor=4: processes 4 elements per cycle
    cycles = 0
    sum_accum = 0
    
    for start in range(0, 8, 4):  # 4 elements at a time
        # These 4 multiplications happen IN PARALLEL in hardware
        products = [a[start+j] * b[start+j] for j in range(4)]
        partial_sum = sum(products)
        sum_accum += partial_sum
        cycles += 1
        print(f"Cycle {cycles}: process elements [{start}:{start+4}], "
              f"partial_sum = {partial_sum:.2f}, accumulator = {sum_accum:.2f}")
    
    print(f"\nFinal result: {sum_accum:.2f} in {cycles} cycles")
    print(f"Without unrolling: would take 8 cycles")
    print(f"With full unrolling (factor=8): would take 1 cycle")

hls_dot_product_simulation()
```

### 4.5 HLS 的权衡

| 方法 | 开发时间 | 性能 | 控制程度 |
|:---|:---|:---|:---|
| 手写 RTL（Verilog） | 数周至数月 | 最佳（100%） | 完全 |
| HLS（C/C++） | 数天至数周 | 良好（70～90%） | 中等 |
| 预制 IP 核 | 数小时 | 各异 | 有限 |

> **何时使用 HLS**：快速原型比最后 10% 性能更重要时。多数研究实验室与初创公司使用 HLS；Nvidia、Google 等大公司为量产 ASIC 编写手工 RTL。

---

## 5. 定制芯片的功耗优势

为什么付出这些努力，而不直接使用 GPU？

### 能耗对比

```mermaid
flowchart LR
    subgraph CPU["🖥️ CPU"]
        C1["100W for<br/>1 TOPS"]
    end
    
    subgraph GPU["🎮 GPU"]
        G1["300W for<br/>300 TOPS"]
    end
    
    subgraph FPGA["🔧 FPGA"]
        F1["25W for<br/>50 TOPS"]
    end
    
    subgraph ASIC["⚡ Custom ASIC"]
        A1["5W for<br/>50 TOPS"]
    end
    
    style CPU fill:#F44336,color:#fff
    style GPU fill:#FF9800,color:#fff
    style FPGA fill:#2196F3,color:#fff
    style ASIC fill:#4CAF50,color:#fff
```

| 平台 | 性能 | 功耗 | 能效（TOPS/W） |
|:---|:---|:---|:---|
| CPU | 1 TOPS | 100W | 0.01 |
| GPU（A100） | 312 TOPS | 300W | ~1 |
| FPGA | 50 TOPS | 25W | 2 |
| 定制 ASIC | 50 TOPS | 5W | **10** |

**定制 ASIC 更高效的原因**：
1. **无浪费逻辑**：每个晶体管服务于特定算法
2. **无需取指/译码**：数据直接流过流水线
3. **优化存储**：数据通路针对准确的访问模式设计
4. **电源门控**：未使用模块可彻底关闭

> **最重要的应用场景**：智能手表、物联网传感器、无人机等边缘设备，功率预算以毫瓦计。5W ASIC 可以完成 300W GPU 的工作，使电池供电的 AI 推理成为可能。

---

## 核心要点

- 加速器系统包含**计算**（MAC 阵列）、**存储层次**（寄存器 → SRAM → DRAM）与**互连**（AXI 总线）
- **片外 DDR 比片上 SRAM 慢约 100 倍，访问能耗高约 100 倍**，减少传输至关重要
- **FPGA** 支持快速原型（数天、约 500 美元）；**ASIC** 面向量产提供最高性能（数月、100 万美元以上）
- **HLS** 通过 pragma 把 C/C++ 转成硬件，以部分性能换取大幅缩短开发周期
- 对特定 AI 工作负载，定制 ASIC 的能效可比 GPU 高 **10～100 倍**

---

## 练习题

### 题目 1：系统架构设计

> **背景**：*EdgeVision Corp* 正设计在 FPGA 上运行 CNN 的系统，以每秒 30 帧进行实时目标检测。
>
> **已知**：
> - CNN：10M 个 FP32 参数，共 40 MB
> - FPGA 片上 BRAM：2 MB
> - DDR 带宽：25 GB/s
> - 每帧需处理全部 10M 参数
>
> **任务**：
> - (a) 参数能全部放入 BRAM 吗？若不能，每帧加载几次 DDR？[2]
> - (b) 每次加载耗时多少？系统能否达到 30 FPS？[2]
> - (c) 提出双缓冲策略，需要额外多少 BRAM？[2]

<details>
<summary><b>解答</b></summary>

**(a)** BRAM 容量：
- 模型 40 MB，BRAM 2 MB
- **不能**全部放入
- 每帧 DDR 加载次数：⌈40/2⌉ = **20 次**

**(b)** 加载时间：
- 每次 2 MB / 25 GB/s = 0.08 ms = **80 μs**
- 共 20 × 80 μs = **每帧 1.6 ms**
- 30 FPS 每帧预算：1000/30 = **33.3 ms**
- 加载占 1.6/33.3 = **4.8% 帧预算**
- **✅ 可以**，还剩 31.7 ms 计算时间

**(c)** 双缓冲：
- 将 BRAM 划为两个 1 MB 缓冲区 A、B
- 计算核处理 A 中的第 N 块时，DDR 将第 N+1 块载入 B
- 下一轮从 B 计算、往 A 加载
- **无需额外 BRAM**，只须将已有 2 MB 平分
- 优点：完全隐藏 DDR 加载延迟，计算核不因等待数据而停顿

</details>

### 题目 2：HLS 设计空间探索

> **背景**：使用 HLS 在 FPGA 实现长 256 的向量点积。
>
> **已知**：
> - FPGA 有 100,000 LUT 和 200 个 BRAM 块
> - FP32 乘法器：500 LUT
> - FP32 加法器：200 LUT
>
> **任务**：
> - (a) `#pragma HLS UNROLL factor=1`（不展开）时需几个乘法器？延迟多少？[1]
> - (b) 展开因子 16 时，乘法器、延迟与 LUT 用量各是多少？[2]
> - (c) 100K LUT 预算下可容纳的最大展开因子是多少？[2]

<details>
<summary><b>解答</b></summary>

**(a)** 不展开（因子 1）：
- **1 个**乘法器
- 256 乘法周期 + 255 累加周期 = **511 周期**
- 实际采用流水线时更接近 256 周期

**(b)** 展开因子 16：
- **16 个**乘法器，每周期 16 次乘法
- 加法器：原文称每层 16 个，部分和共约 15 个，加 1 个累加器，合计约 16 个
- 延迟：⌈256/16⌉ = 16 轮 ×（1 乘法 + ⌈log₂16⌉ = 4 加法级）≈ **80 周期**
- LUT：16 × 500 + 16 × 200 = 8,000 + 3,200 = **11,200（11.2%）**

**(c)** 最大展开因子：
- 100,000 LUT 预留 20% 给控制/路由，可用约 80,000
- 每展开单元：500 + 200 = 700 LUT
- 最大因子：⌊80,000/700⌋ = **114**
- 实用限制：向下取 2 的幂，得 **64**
- 因子 64 时：64 × 700 = 44,800 LUT（44.8%）
- 延迟：⌈256/64⌉ × (1+6) = 4 × 7 = **28 周期**

</details>

### 题目 3：ASIC 与 FPGA 决策

> **背景**：*SmartWatch AI* 为下一代可穿戴健康监测器选择 FPGA 或 ASIC，设备运行心律分类小型神经网络。
>
> **已知**：
> - 预计年产量 500,000 台
> - FPGA：每台 15 美元、空闲功耗 200 mW、峰值 50 GOPS
> - ASIC 一次性工程费用（NRE）：3,000,000 美元
> - ASIC：每台 2 美元、空闲功耗 20 mW、峰值 100 GOPS
> - 电池：300 mAh、3.7V
>
> **任务**：
> - (a) 产量多少时 ASIC 比 FPGA 便宜？[2]
> - (b) 假设持续以空闲功耗运行，计算两方案续航。[2]
> - (c) 应选择哪个方案？从成本和技术两方面说明。[2]

<details>
<summary><b>解答</b></summary>

**(a)** 盈亏平衡：
- FPGA 总成本 = 15 美元 × N
- ASIC 总成本 = 3,000,000 美元 + 2 美元 × N
- 15N = 3,000,000 + 2N → 13N = 3,000,000 → N ≈ **230,769 台**
- **年产 500,000 台已远超平衡点**
- 500K 台 FPGA 成本 750 万美元；ASIC 为 300 万 + 100 万 = 400 万美元

**(b)** 续航：
- 电池能量：300 mAh × 3.7V = 1,110 mWh
- **FPGA**：1,110 / 200 = **5.55 小时**
- **ASIC**：1,110 / 20 = **55.5 小时**，约 2.3 天
- **同一电池 ASIC 续航长 10 倍**

**(c)** 建议 **ASIC**：

| 因素 | FPGA | ASIC | 优胜 |
|:---|:---|:---|:---|
| 500K 台成本 | 750 万美元 | 400 万美元 | ASIC |
| 续航 | 5.5 小时 | 55.5 小时 | ASIC |
| 性能 | 50 GOPS | 100 GOPS | ASIC |
| 上市时间 | 快 | 慢（12～18 个月） | FPGA |
| 灵活性 | 可更新 | 固定 | FPGA |

对于 500K 产量的可穿戴设备，ASIC 明显更优：
- **续航长 10 倍**，对可穿戴设备至关重要
- 量产时**节省 350 万美元**
- **性能高 2 倍**，支持更复杂模型

唯一风险是 12～18 个月开发时间。合理策略是**先用 FPGA 验证原型**，再 ASIC 流片量产。

</details>

---

译注：本章规格、价格、功耗与比例均为原文提供的示例，不是当前采购参数。HBM 的主要优势是带宽，原文延迟不可普遍适用。HLS 对数学函数和动态循环的支持取决于工具；II=1 是目标而非保证，且表示迭代启动间隔，不是完整点积每周期出一个结果。双缓冲只有在计算与传输时间适配时才能隐藏传输，并仍有首次装载开销。

[English](04_system_architecture_and_hls.md)
