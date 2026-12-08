# 存储层次与 Roofline 模型

> **学习目标**
> - 构建并解读硬件加速器的 Roofline 图
> - 区分受计算限制与受存储限制的工作负载
> - 理解算术强度及数据复用如何把工作负载向图的右侧移动
> - 计算脊点，确定最优架构平衡

---

## 1. 根本限制：存储墙

前面介绍加速器如何使用大型 MAC 阵列。256×256 TPU 阵列有 65,536 个乘法器；原文称 1 GHz 下理论上可计算**每秒 131 万亿次 MAC**。

但有一个前提：数据须始终准确地位于最快内部 SRAM/寄存器中，否则 MAC 只能空闲。片外 DRAM 访问历来远慢于 MAC，这种差距称为**存储墙**。

如果每次计算都从 DRAM 获取新数据，性能就会崩溃。哪怕有 100 万个 MAC，总线只能喂饱 1,000 个时，其余 999,000 个也只会耗电等待。

---

## 2. 算术强度

判断网络是否受存储墙影响，需要计算**算术强度**，也称操作强度，即每字节存储流量对应的运算数。

$$ \text{算术强度（FLOPs/Byte）}=\frac{\text{总计算量（FLOPs 或 MAC）}}{\text{从存储器收发的总字节数}} $$

### 例子

全连接层将 1×1000 向量乘 1000×1000 矩阵。
- 总 MAC：1000×1000 = 1,000,000。
- 8 位精度下所需存储：矩阵与向量约 1,000,000 字节。
- 算术强度 = 1,000,000/1,000,000 = **1 次运算/字节**。

强度 1 很低，说明该层十分依赖存储。

相反，大滑动窗口的二维卷积在数千像素上复用相同权重，容易达到 **30～50 次运算/字节**，适合硬件加速。

---

## 3. Roofline 模型

**Roofline 模型**是架构师理解加速器性能上界的可视化工具，横轴为算术强度，纵轴为实际每秒运算数。

Roofline 由芯片两个物理上限组成：
1. **计算屋顶**：由 MAC 数和时钟决定的最大峰值运算率。
2. **存储屋顶（斜线）**：存储带宽约束下可持续的最大运算率。

```mermaid
xychart-beta
    title "The Roofline Model"
    x-axis "Arithmetic Intensity (Operations/Byte)" 1 --> 100
    y-axis "Performance (Operations/Sec)" 0 --> 100
    line [10, 20, 30, 40, 50, 50, 50, 50, 50]
```

*想象上图：性能先受带宽约束沿斜线增长，直到碰到水平计算上限。*

方程为：
$$ \text{可达性能}=\min\begin{cases}\text{峰值算力（TOPS）}\\\text{峰值存储带宽（TB/s）}\times\text{算术强度（OPS/Byte）}\end{cases} $$

### 3.1 两个区域

倾斜存储屋顶与水平计算屋顶的交点称为**脊点（Ridge Point）**。

1. **脊点左侧（受存储限制）**：
   - 算术强度低。
   - 性能由 DDR 总线传输字节的速度限制。
   - 例子：小批次 FC 层、等待 KV 缓存的注意力运算。
   - 再加 MAC **毫无作用**，总线已是瓶颈。
2. **脊点右侧（受计算限制）**：
   - 算术强度高，例如有效复用权重。
   - 性能被实际 MAC 数量决定的峰值算力限制。
   - 例子：大批次卷积层。
   - 此时更快存储总线**毫无作用**。

### 3.2 架构平衡：脊点

**脊点**是加速器资料中最重要的数值，告诉你精确平衡位置。
- **高脊点**：算力强、总线相对弱，仅在高度优化的特定内核上快。
- **低脊点**：相对算力配置很强且昂贵的总线，易于编程，但制造贵。
原文称 Google TPU v1 以约 250 Ops/Byte 的高脊点著称，用户需大批次与密集分块才能“碰到屋顶”。

---

## 4. 如何在 Roofline 下改善性能？

算法运行不佳时，模型给出优化方向：

A. **受存储限制（左侧）**：
- **增大批次**：同一权重矩阵服务多个输入，提高复用。
- **循环分块**：模块 5 中的分块让数据片上停留更久，提高算术强度。
- **量化**：FP32 转 INT8 可使算术强度提高四倍，将工作负载右移。

B. **受计算限制（右侧）**：
- 已达硬件峰值，需要更高时钟或更多物理 MAC 才能更快。
- **稀疏性**：非结构化或 N:M 稀疏（模块 5）通过减少实际运算，在同样逻辑结果下“突破”按稠密运算计数的屋顶。

### 代码示例：Roofline 计算器

```python
def roofline(peak_compute_tops, peak_bw_gbs, arithmetic_intensity):
    """Calculate attainable performance under the Roofline model."""
    peak_compute = peak_compute_tops * 1e12          # Convert TOPS to OPS
    peak_bw = peak_bw_gbs * 1e9                      # Convert GB/s to B/s
    memory_roof = peak_bw * arithmetic_intensity     # OPS from memory limit
    attainable = min(peak_compute, memory_roof)
    
    ridge_point = peak_compute / peak_bw
    bound = "Compute-Bound" if arithmetic_intensity >= ridge_point else "Memory-Bound"
    
    return attainable / 1e12, ridge_point, bound

# NVDLA-like accelerator: 12 TOPS, 48 GB/s
for ai in [10, 100, 250, 500]:
    perf, ridge, bound = roofline(12, 48, ai)
    print(f"AI={ai:4d} OPS/B → {perf:6.2f} TOPS ({bound})")
# AI=  10 OPS/B →   0.48 TOPS (Memory-Bound)
# AI= 100 OPS/B →   4.80 TOPS (Memory-Bound)
# AI= 250 OPS/B →  12.00 TOPS (Compute-Bound)  ← Ridge Point
# AI= 500 OPS/B →  12.00 TOPS (Compute-Bound)
```

---

## 5. 例题：NVDLA 上的三个层

评估视觉模型在 **NVDLA** 上的三种层：峰值算力 12 TOPS、峰值带宽 48 GB/s，脊点 250 OPS/B。

| 层类型 | 算术强度 | 限制 | 可达性能 | 效率（实际/峰值） |
|:-----------|:---------------------------|:------|:-----------------------|:---------------------------------|
| **逐点 1×1** | 4 OPS/B | 存储 | 4×48 ≈ **0.19 TOPS** | 1.6%，很差 |
| **逐通道 3×3** | 25 OPS/B | 存储 | 25×48 = **1.2 TOPS** | 10%，较差 |
| **普通卷积 3×3** | 300 OPS/B | 计算 | **12 TOPS** | 100%，理想 |

**结论**：简单 1×1 卷积缺少数据，约 98% 硬件空闲。应实现**循环分块**，把权重缓存于 SRAM、提高算术强度，而非增加 MAC。

---

## 练习题

### 题目 1：计算脊点

> **背景**：NVDLA 峰值算力 12 TOPS，AXI 总线峰值带宽 48 GB/s。
>
> **任务**：
> - (a) 脊点算术强度是多少？[2]
> - (b) 若某层为 100 OPS/Byte，受计算还是存储限制？[1]
> - (c) 可达性能是多少？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 脊点：
- 存储屋顶等于峰值计算
- 峰值计算 = 峰值带宽 × 算术强度
- 12 TOPS = 48 GB/s × AI
- AI = (12×10¹²)/(48×10⁹) = **250 次运算/字节**。

**(b)** 100 < 250，位于左侧斜线区域，**受存储限制**。

**(c)** 性能：
- 48 GB/s × 100 OPS/Byte = 4800 GOPS = **4.8 TOPS**。
- 硬件虽有 12 TOPS，存储瓶颈使其只能达到 4.8 TOPS。

</details>

### 题目 2：移动工作负载点

> **背景**：StartupX 聘你优化自研加速器上的 LLM。当前注意力内核算术强度 **30 OPS/Byte**，硬件脊点 **100 OPS/Byte**。
>
> **任务**：
> - (a) 当前受计算还是存储限制？[1]
> - (b) 假设用模块 7 的 **KV 缓存**减少流量，使 AI 达 **120 OPS/Byte**，吞吐 TOPS 提高几倍？[2]

<details>
<summary><b>解答</b></summary>

**(a)** AI 30 < 脊点 100，**受存储限制**。

**(b)** 吞吐增加：
- **优化前**：设峰值带宽为 B，性能为 30B。
- **优化后**：120 > 100，变为**受计算限制**，达到峰值算力。
- 峰值算力 = 脊点 × B = 100B。
- 加速比 = 100B/30B = **3.33 倍**。
- 虽然 AI 增加 4 倍，性能仅提高 3.33 倍，因为中途碰到计算屋顶。

</details>

---

译注：一次 MAC 计两次运算时，65,536 个 1 GHz MAC 是 65.536 TMAC/s，或 131.072 TOPS；原文“131 Tera-MACs”单位有误。上一章 TPU v1 的 92 TOPS 与 34 GB/s 对应约 2706 OPS/B，和本章 250 不一致。各层算术强度并非由卷积类型唯一决定。Roofline 给出理想上界，不保证实际达到；KV 缓存减少重复计算，但不能普遍保证算术强度上升。原文第 1 道题缺少 `</details>`，中文版已补齐折叠结构。

[← 上一章：数据流](02_dataflow_taxonomies.zh-CN.md) | [下一章：Eyeriss 案例 →](04_eyeriss_case_study.zh-CN.md)

[English](03_memory_roofline_model.md)
