# 脉冲神经网络（SNN）

> **学习目标**
> - 理解泄漏积分发放（LIF）模型与普通人工神经元的区别
> - 区分频率编码与时间编码
> - 理解时间作为神经形态计算主动变量的作用
> - 描述用于无监督学习的脉冲时序依赖可塑性（STDP）

---

## 1. 告别浮点矩阵

传统人工神经网络 ANN 以静态连续实数（如 0.783）表示信息。标准人工神经元为 MAC 后接静态激活：

$$y=\text{ReLU}\left(\sum W_iX_i+b\right)$$

生物神经元不互传数值，而传递**动作电位/脉冲**。脉冲是二值事件：在时刻 t 发生或不发生。

**脉冲神经网络（SNN）**被称为第三代神经网络，原生处理离散时间事件。
- 无需浮点 MAC。
- 不必输入乘权重。
- 输入脉冲到达时，直接把突触权重**加到**内部电压。

---

## 2. 泄漏积分发放（LIF）模型

Intel Loihi、IBM TrueNorth 等神经形态硬件常用 **LIF** 神经元。

它保存称为**膜电位 $V_{mem}$** 的电压状态。

### LIF 三个阶段：
1. **积分**：前级脉冲到达，突触权重立即加到膜电位。
2. **泄漏**：像漏水桶，电位随时间衰减到静息值 0.0，关注*近期*事件、遗忘远期历史。
3. **发放**：密集脉冲使膜电位越过阈值（如 1.0），神经元沿轴突向下一层发出一个二值脉冲，随后复位至 0.0。

```mermaid
flowchart LR
    subgraph Synapses
        S1["Spike! (+0.4)"] 
        S2["Spike! (+0.5)"]
        S3["Spike! (+0.3)"]
    end
    
    subgraph LIF Neuron
        V["Membrane Potential (V)"]
        L["Leak (decay over time)"]
        T{"V > Threshold?"}
        
        V --> L
        V --> T
    end
    
    S1 --> V
    S2 -.->|"Time delay"| V
    S3 --> V
    
    T -->|"Yes"| OUT["Fire Spike! 💥<br/>(Reset to 0)"]
    
    style OUT fill:#F44336,color:#fff
```

### 硬件优势

不再用耗能的大型 MAC 阵列乘小数，LIF 加速器像大型存储累加阵列，仅异步路由事件触发时执行整数加法。

---

## 3. 脉冲如何编码信息？

只有 1/0 脉冲，如何表示像素亮度 0.78 或语音频率？主要有两种把连续数据变为离散脉冲的方法。

### 3.1 频率编码

以**脉冲频率**表示数值。
- 亮像素 1.0：每秒发放 100 次。
- 暗像素 0.2：每秒 20 次。
- 黑像素 0.0：完全静默。

*优点*：容错性高。
*缺点*：可能能效很低，传一个数需最多 100 个物理事件，抵消神经形态优势。

### 3.2 时间编码（首脉冲时间）

以**何时发放**表示数值。
- 亮像素 1.0：在 t=1 ms 发一个脉冲。
- 暗像素 0.2：延迟至 t=50 ms 发一个脉冲。

**硬件收益：**
原文称**时间维度可替代位深**。数字 CPU 的 32 位精度需 32 条物理线及大型乘法器；神经形态芯片则可用单线脉冲到达的精确时刻表达相同精度，以高分辨率时间替代空间逻辑。
每像素只发 **1 个脉冲**，原文将此称为理论最小推理能耗。

### 代码示例：频率与时间编码

```python
import numpy as np

def encode_rate(value, duration=100):
    """Frequency-based coding."""
    # A value of 0.8 fires 80% of the time
    return (np.random.rand(duration) < value).astype(int)

def encode_temporal(value, duration=100):
    """Time-to-first-spike coding."""
    # A high value (1.0) fires at t=1, low value (0.1) fires at t=90
    spike_train = np.zeros(duration)
    fire_time = int((1.0 - value) * (duration - 1))
    spike_train[fire_time] = 1
    return spike_train

val = 0.7
rate_spikes = encode_rate(val)
temp_spikes = encode_temporal(val)

print(f"Value: {val}")
print(f"Rate Coding Spikes:     {np.sum(rate_spikes)} spikes")
print(f"Temporal Coding Spikes: {np.sum(temp_spikes)} spike (Always 1!)")
```

---

## 5. 例题：泄漏积分发放跟踪

跟踪具有衰减膜电位的数字 LIF。

**参数：**
- **阈值**：100 mV
- **突触权重**：每脉冲 +40 mV
- **泄漏**：每步降低当前电位的 10%

| 时间 | 事件 | 电位计算 | 新电位 | 发放？ |
|:-----|:------|:------------------------|:------------|:------|
| 0 | 开始 | 0 | 0 | 否 |
| 1 | 脉冲 | 0×0.9+40 | 40 | 否 |
| 2 | 静默 | 40×0.9 | 36 | 否 |
| 3 | 脉冲 | 36×0.9+40 | 72.4 | 否 |
| 4 | 脉冲 | 72.4×0.9+40 | **105.16** | **是** |
| 5 | 复位 | 0 | 0 | 否 |

**结论**：“历史”很重要。如果 t=4 的脉冲延迟至 t=10，之前电位可能已泄漏，神经元便不发放。这种内在时间滤波使 SNN 适合语音和视频。

---

## 4. 脉冲时序依赖可塑性（STDP）

SNN 如何学习？传统反向传播需要微积分链式法则及连续平滑导数。二值脉冲的阈值操作不可按普通平滑函数直接求导。

现代研究者用**代理梯度**等近似训练 SNN，神经形态硬件还可采用生物启发的 **STDP**。

STDP 是局部无监督规则，无需标签、损失函数或中央 GPU 计算全局梯度。

**规则：**突触权重只根据突触前输入脉冲与突触后输出脉冲的时间差改变。
1. **长时程增强 LTP**：输入在输出*稍前*到达，说明有助于发放，**增大权重**。
2. **长时程抑制 LTD**：输入在输出*稍后*到达，没有促成本次发放，**减小权重**。

```mermaid
flowchart TD
    subgraph STDP ["The STDP Learning Rule"]
        direction LR
        PrePost["Pre-spike before Post-spike<br/>(t_post - t_pre > 0)"] -->|Potentiation| UP["Increase Weight<br/>(Delta_w > 0)"]
        PostPre["Post-spike before Pre-spike<br/>(t_post - t_pre < 0)"] -->|Depression| DOWN["Decrease Weight<br/>(Delta_w < 0)"]
    end
    
    style UP fill:#4CAF50,color:#fff
    style DOWN fill:#F44336,color:#fff
```

**为何高效：**
传统反向传播需要全局观察网络、计算并回传误差。**STDP 严格局部**，突触只需知道两端神经元的脉冲时间，可在芯片中**异步、分布式学习**，无需中央控制器计算全局梯度。

---

## 核心要点

- SNN 用二值脉冲代替浮点激活，以**积分发放**加法累加器代替沉重 MAC。
- LIF 的**泄漏**使神经元关注事件的时间邻近性。
- **时间编码**用单脉冲的特定到达时刻携带信息，具有巨大节能潜力；原文称可相当于 32 位浮点信息。
- **STDP** 是生物合理的局部无监督学习替代方案，可在边缘观察时序学习，无需全局导数。

---

## 练习题

### 题目 1：积分发放动态

> **背景**：数字 LIF 每步 1 ms，静息 0.0，阈值 1.0，每毫秒电位减 0.1，脉冲权重 0.5。
>
> 时间线：t=1 有脉冲，t=2 静默，t=3、t=4 各有脉冲。
>
> **任务**：
> - (a) 跟踪 t=1～4 各步末膜电位，先泄漏后加脉冲。[3]
> - (b) 何时发放？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 电位：
- **t=1**：从 0 开始，泄漏按静息下限为 0，收到 +0.5，末值 **0.5**。
- **t=2**：无脉冲，0.5−0.1 = **0.4**。
- **t=3**：0.4−0.1+0.5 = **0.8**。
- **t=4**：0.8−0.1+0.5 = 1.2，达到 1.0，发放并复位，末值 **0.0**。

**(b)** 在 **t=4** 发放。

</details>

### 题目 2：每突触事件能量

> **背景**：比较 GPU 32 位 MAC 与 Loihi 类突触事件。
> - GPU MAC：含 DRAM 读取共 200 pJ。
> - Loihi 突触事件：本地加法 0.02 pJ。
>
> **任务**：
> - (a) 十亿次操作各需多少能量？[1]
> - (b) 网络 90% 稀疏，只有 10% 发放时，Loihi 能量怎样变化？[1]

<details>
<summary><b>解答</b></summary>

**(a)** 总能量：
- GPU：$10^9×200\ \mathrm{pJ}=\mathbf{0.2\ J}$。
- Loihi：$10^9×0.02\ \mathrm{pJ}=\mathbf{0.00002\ J}$。

**(b)** 稀疏影响：
- 没有跳零硬件的 GPU 即使输入零仍执行十亿次乘法。
- SNN 只有事件才执行操作，10% 发放即 1 亿次。
- 新能量 0.1×0.00002 = **0.000002 J**。
- **结果**：在题设模型中，简化运算与事件稀疏结合，能效提高 **100,000 倍**。

</details>

---

译注：时间编码精度受时间窗口、时钟分辨率、噪声和抖动限制，单脉冲不能无条件携带 32 位精度；毫秒级窗口也有延迟代价。数字 SNN 仍可能使用乘法实现泄漏或其他动力学。题目能量值是给定假设，不作为真实 Loihi 规格，且未计路由、静态功耗。章节 5 在 4 前出现的编号顺序按原文保留，第 1 题缺失的折叠闭合已补齐。

[← 上一章：类脑计算](01_brain_inspired_computing.zh-CN.md) | [下一章：ReRAM 存内计算 →](03_compute_in_memory_reram.zh-CN.md)

[English](02_spiking_neural_networks.md)
