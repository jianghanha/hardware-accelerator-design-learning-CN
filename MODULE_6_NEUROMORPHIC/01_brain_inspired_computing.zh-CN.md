# 类脑计算

> **学习目标**
> - 理解冯·诺依曼架构用于 AI 时的根本瓶颈
> - 定义存储与计算的物理分离，并理解其低效原因
> - 学习大脑如何通过共置和异步脉冲避免瓶颈
> - 介绍事件驱动架构，尤其是动态视觉传感器（DVS）

---

## 1. 冯·诺依曼瓶颈

自 1940 年代以来，CPU、GPU、TPU 等几乎所有计算机都基于**冯·诺依曼架构**。

其核心特征是存储数据的存储器与处理数据的计算部分**物理分离**。

```mermaid
flowchart LR
    subgraph Compute
        ALU["ALU (Registers)"]
    end
    
    subgraph The Bottleneck
        BUS["Data Bus<br/>(Narrow, Slow, Power Hungry)"]
    end
    
    subgraph Memory
        DRAM["DRAM / SRAM"]
    end
    
    DRAM <-->|"Wait for Data"| BUS
    BUS <-->|"Compute & Return"| ALU
    
    style BUS fill:#F44336,color:#fff
```

对文字处理器等传统软件，这通常可接受。但 AI 仅计算一个输出像素，就需要数千权重和激活不断跨总线传送。

这形成**冯·诺依曼瓶颈**：总线限制 ALU 速度。电信号跨厘米级主板或毫米级芯片搬运，产生大量热量，原文称可占推理能耗 90%。

无论计算阵列多快，芯片大部分时间仍可能等待存储响应。

---

## 2. 从生物学寻找启发

人脑约有 **860 亿神经元**与 **100 万亿突触**，原文将其等效处理能力估为 **1 ExaFLOP，即每秒约 $10^{18}$ 次运算**。
*运行 ChatGPT 的大型 GPU 集群也可能达到这一量级。*

差别在于 GPU 集群消耗**兆瓦级**功率，需要工业水冷；大脑消耗 **20W**，靠食物供能。

生物系统为何高效约 100,000 倍？

### 2.1 存储与计算共置

生物大脑中存储与计算没有分离：
- **突触（存储）**保存权重，即化学连接强度。
- **神经元（计算）**累计信号并发放。

二者交织，神经元计算时使用自己的局部突触，无需经计算机式总线传权重。

### 2.2 异步稀疏发放

数字芯片运行于**全局时钟**，如 2 GHz。原文形容每个晶体管每秒都跳动 20 亿次，不论有用计算还是保存零都耗电。

大脑是**异步**的，没有全局时钟。神经元积累足够输入才触发**动作电位/脉冲**。发放有代谢成本，因此网络很稀疏：任意毫秒内活跃者可能少于 1%，其余 99% 仅有较低基线能耗。

---

## 3. 神经形态工程

**神经形态工程**设计模仿这些生物现象的定制芯片，突破冯·诺依曼瓶颈。

不是用 PyTorch 等软件在 CPU 上*模拟*网络，而构建本身*就是*网络的物理模拟电路。

两大策略：
1. **时间域计算**：脉冲神经网络（SNN），用时间中的离散电压脉冲编码数据。
2. **物理域计算**：存内计算（CIM），在 SRAM 或 ReRAM 内以欧姆定律等物理过程计算。

*第 2、3 章将详细讨论。*

---

## 4. 事件驱动传感器（硅视网膜）

异步神经形态芯片需要异步数据，标准相机并不适合。

普通相机固定 30 FPS。安防相机看着空房间时：
- 拍摄 200 万像素照片。
- 发送 200 万数字像素至 CPU。
- 33 ms 后重复。
- 为传输未变化背景浪费大量带宽。

### 解决方案：动态视觉传感器（DVS）

DVS 也称事件相机或硅视网膜，模仿眼睛。每个像素完全独立、异步，仅检测到**亮度变化**时发出一个事件。

**输出格式**：不是每帧一个 `(Height,Width,3)` 矩阵，而是异步流 `(x,y,timestamp,polarity)`。

```mermaid
flowchart TD
    subgraph Standard Camera
        SC["Full Frame t=1"] -->|33ms| SC2["Full Frame t=2"]
        SC2 -->|"Millions of pixels<br/>Even if stationary"| GPU["GPU"]
    end
    
    subgraph Event Camera DVS
        D[Player moves arm] --> P["Pixel (x=10, y=14) detects + change"]
        P -->|"Microsecond lag"| SNN["Outputs Spike: (10, 14, 1.002ms, +1)"]
        D2[Background Wall] --> P2["Pixel detects no change"]
        P2 -->|"Silence"| NONE["Outputs nothing. Zero bandwidth."]
    end
    
    style SC fill:#F44336,color:#fff
    style P fill:#4CAF50,color:#fff
```

**硬件意义：**
1. **功耗**：原文称 DVS 可为微瓦级。
2. **延迟**：无需等待 33 ms 帧周期，可用微秒时间分辨率捕捉高速运动，如飞行子弹。
3. **带宽**：仅发送变化，如运动物体边缘，原文称流量可减少 99%。

事件相机搭配 Intel Loihi 等异步 SNN 芯片，可实现类脑边缘 AI。

### 代码示例：模拟 DVS 事件生成

```python
import numpy as np

def simulate_dvs_pixel(prev_brightness, curr_brightness, threshold=0.1):
    """Simulate the logic of a single DVS pixel."""
    diff = curr_brightness - prev_brightness
    
    if diff > threshold:
        return (True, +1)  # ON Event (Brighter)
    elif diff < -threshold:
        return (True, -1)  # OFF Event (Darker)
    else:
        return (False, 0)  # No Event (Silent)

# Imagine a pixel watching a moving object
brightness_over_time = [0.5, 0.51, 0.7, 0.75, 0.2, 0.21]
prev = brightness_over_time[0]

print("Time | Value | Event")
print("-" * 22)
for t, val in enumerate(brightness_over_time[1:], 1):
    fired, polarity = simulate_dvs_pixel(prev, val)
    event_str = f"Spike({polarity:+})" if fired else "Silent"
    print(f"t={t}  | {val:.2f}  | {event_str}")
    prev = val
```

---

## 5. 例题：移动单个比特的能量

计算冯·诺依曼瓶颈为何也是热问题。

**参数：**
- **ALU 操作**：每比特乘法 0.1 pJ。
- **存储搬运**：每比特从 DRAM 到 ALU 为 100 pJ。

**情境 A：冯·诺依曼 TPU/GPU**
- W 与 X 都从 DRAM 获取。
- 能量 100×2+0.1 = **200.1 pJ**。
- **分析**：99.95% 用于搬运。

**情境 B：神经形态共置突触**
- 权重直接保存在突触电路，仅激活移动。
- 能量 100+0.1 = **100.1 pJ**。
- **分析**：共置存储使此简化模型功耗立即减半。

---

## 核心要点

- **冯·诺依曼瓶颈**来自存储与处理分离，限制性能并增加能耗。
- 大脑的存储（突触）和逻辑（神经元）共置，效率很高。
- 生物网络**异步、稀疏**，事件发生才激活，而非跟随全局时钟反复计算。
- **DVS 事件相机**用像素变化流代替冗余帧，大幅降低流量和延迟，为神经形态芯片提供合适感知输入。

---

## 练习题

### 题目 1：事件相机带宽节省

> **背景**：交通相机以 1920×1080、8 位灰度、30 FPS 记录车辆经过。事件相机看同一场景，一秒内仅 2% 像素亮度变化。
>
> **任务**：
> - (a) 普通相机每秒字节数？[1]
> - (b) 每事件 4 字节（x、y、时间、极性），变化像素各发一次事件，带宽多少？[2]
> - (c) 带宽减少几倍？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 普通相机：
- 每帧 1920×1080 = 2,073,600 像素。
- ×1 字节×30 = **62,208,000 字节/秒，约 62 MB/s**。

**(b)** 事件相机：
- 2% ×2,073,600 = 41,472 像素发放。
- 每事件 4 字节。
- 41,472×4 = **165,888 字节/秒，约 165 KB/s**。

**(c)** 减少比：
- 62,208,000/165,888 = **375 倍**。
- 跟踪车辆运动的同时使用少 375 倍的带宽。

</details>

### 题目 2：时钟功耗与事件功耗

> **背景**：两芯片处理监控视频：A 同步芯片无论内容均以 30 Hz 刷新全部 100 万像素；B 异步芯片只在变化时消耗事件能量。
>
> **任务**：静态场景每秒仅 1000 像素变化，每刷新均 10 nJ，计算功率比。[2]

<details>
<summary><b>解答</b></summary>

- **A**：1,000,000×30 = 30,000,000 次/秒。
- **B**：1000 事件/秒。
- **比值 30,000 倍**。
- **结论**：静态场景中，无需反复确认背景未变，神经形态事件处理的动态能耗可低得多。

</details>

---

译注：人脑等效 FLOPs 与 GPU 并无统一可直接比较的换算。同步芯片并非每个晶体管都随时钟切换，存在数据相关活动和门控；神经元也有静息代谢。DVS 功耗和流量取决于设备与场景，99% 不是保证。事件包 4 字节是题设简化，实际编码需容纳坐标和时间。神经形态硬件也可为数字或混合信号实现，不限于模拟电路。第 1 题折叠闭合已补齐。

[← 返回模块目录](README.zh-CN.md) | [下一章：脉冲神经网络 →](02_spiking_neural_networks.zh-CN.md)

[English](01_brain_inspired_computing.md)
