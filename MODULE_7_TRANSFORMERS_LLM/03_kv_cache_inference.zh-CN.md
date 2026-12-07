# LLM 推理中的 KV 缓存

> **学习目标**
> - 区分 Transformer 训练与推理的计算模式
> - 识别自回归生成模型的重复计算瓶颈
> - 解释键值（KV）缓存架构与存储占用

---

## 1. 训练与自回归推理

**训练**时，Transformer 并行处理：把整篇千词文档一次送入 Q、K、V 计算，执行前两章的大型矩阵乘法，计算损失并反向传播。

**推理**生成文本时是**自回归**的：
- 读取提示。
- 生成词元 1。
- 将词元 1 追加到提示，再运行网络生成词元 2。
- 再运行网络生成词元 3。

生成 800 词文章，原文以 800 轮连续运行千亿参数模型说明其开销。

---

## 2. 重复计算问题

观察数学冗余。

输入 `["The","cat","sat","on"]`，预测 `"the"`。模型把四个词元转成 Q、K、V，计算注意力并输出。

然后输入 `["The","cat","sat","on","the"]`，预测 `"mat"`，若又将全部五个词元转为 Q、K、V，就重复计算刚算过的前四项 K、V。

**浪费就在这里。**权重投影 W_K、W_V 不变，历史词元对应 K、V 可保持不变，每轮重算会浪费大量 FLOPs。

---

## 3. KV 缓存方案

工程师因此使用 **KV 缓存**，把每个词元的 K、V 保存在 GPU 显存，而非重算整个序列。

### 两阶段节奏

LLM 推理分成不同的硬件负载：
1. **预填充（Prefill）**：一次读取 500 词提示，使用大规模**矩阵矩阵**运算，像训练一样算术强度高，常**受计算限制**，位于 Roofline 右侧。
2. **解码（Decode）**：逐词元生成，每步执行**矩阵向量**运算。单请求新输入长度为 1，权重复用低，常严重**受存储限制**。可能为一个词元从 HBM 读 140GB 权重。

### 缓存逐步工作方式

1. **预填充，第 0 轮**：
   - 并行计算 N 词元提示的 Q、K、V。
   - 保存 N 组 K、V 向量。
2. **解码，第 1 轮**：
   - 仅输入预测出的第 N+1 词元。
   - 计算一个新查询 $q_{N+1}$。
   - 读历史第 1～N 个键。
   - 计算 $\text{dot}(q_{N+1},\text{Cache}_K)$。
   - 按注意力加权组合历史值。
3. **解码，第 2 轮**：
   - 重复，此时历史范围扩至 1～N+1。

**观察**：每生成一个词元，缓存更长，下一步历史注意力计算也更昂贵。

### 代码示例：模拟 KV 缓存增长

```python
import torch

class KVCacheSimulator:
    def __init__(self, layers, heads, dim):
        self.cache_k = [[] for _ in range(layers)]
        self.cache_v = [[] for _ in range(layers)]
        
    def generate_token(self, new_k, new_v):
        """Append new token projections to the cache."""
        for i in range(len(self.cache_k)):
            self.cache_k[i].append(new_k[i])
            self.cache_v[i].append(new_v[i])
            
        # The 'context length' is now the number of items in the cache
        return len(self.cache_k[0])

# Simulating a small model (2 layers, 4 heads, 64 dim)
sim = KVCacheSimulator(layers=2, heads=4, dim=64)

for i in range(5):
    # Dummy projections for a new word
    k = torch.randn(2, 4, 64)
    v = torch.randn(2, 4, 64)
    length = sim.generate_token(k, v)
    print(f"Token {i+1} generated. Total KV Cache Context: {length} tokens")
```

---

## 4. 例题：解码中的带宽墙

计算生成一个词元的算术强度。

**模型**：Llama-3-70B，700 亿参数。  
**硬件**：题设 H100，HBM 带宽 2000 GB/s。

**1. 数据加载：**
- 预测单词元，读每个模型权重一次。
- 700 亿 ×2 字节 FP16 = **140 GB**。

**2. 计算：**
- 每词元约 1400 亿 FLOPs，即参数量的两倍。

**3. 算术强度：**
- 140 GFLOPs/140 GB = **1 FLOP/字节**。

**原文结论**：若 H100 脊点约 150，强度 1 深处存储限制区，原文称等待权重的时间比计算高 149 倍，说明 LLM 相对巨大算力仍显得慢。

---

```mermaid
flowchart TD
    subgraph Iter1 ["Iteration 1: Generated 'the'"]
        T1["Prompt: 'The cat sat on'"] --> |Compute| QKV1["All Q,K,V calculated"]
        QKV1 --> OUT1["Output: 'the'"]
        
        QKV1 -.-> |"Save K,V"| CACHE[("KV CACHE<br/>(Massive VRAM Space)")]
    end
    
    subgraph Iter2 ["Iteration 2: Generating 'mat'"]
        T2["New Token ONLY: 'the'"] --> |Compute| QKV2["Only ONE Q,K,V calculated"]
        
        CACHE -.-> |"Load old K,V"| ATTN(("Flash Attention Node"))
        QKV2 --> ATTN
        
        ATTN --> OUT2["Output: 'mat'"]
    end
    
    style CACHE fill:#2196F3,color:#fff
```

### 代价：显存占用膨胀

长上下文（如 100k）可使单用户 KV 占**数十 GB 显存**。

**扩展难题：**
传统 Web 服务的一万用户可能只占部分 CPU 时间；LLM 一万活跃请求则各要 KV。每用户 2GB 时，需 **20,000 GB** 仅保存对话上下文。原文据此解释大型 LLM 服务部署数千 GPU，也包含容纳活跃缓存的原因，不仅是计算。

---

## 核心要点

- LLM 自回归推理逐词元生成序列。
- 朴素生成反复投影历史键和值，冗余很高。
- **KV 缓存**在显存保存历史键值，避免重算。
- KV 缓存以容量换计算速度，长上下文推理因此高度依赖存储。

---

## 练习题

### 题目 1：KV 缓存规模

> **背景**：估算一个用户的 KV 显存。
>
> **模型参数**：32 层、32 注意力头、每头维度 128、FP16 每值 2 字节。
>
> **任务**：提示恰为 N=4096 词元时，初始 KV 占多少 MB？每层 K、V 都需保存。

<details>
<summary><b>解答</b></summary>

**1. 单词元跨全模型：**
- 同时有 K、V 两组。
- 每组全部头：32×128 = 4096 值。
- ×2 字节 = 每词元每层 8192 字节。
- ×32 层 = 262,144 字节。
- 再 ×2 组 = **每词元 524,288 字节**。

**2. 乘序列长度：**
- N=4096。
- 524,288×4096 = **2,147,483,648 字节**。

**3. 换算：**
- 除以 1024² 得 **2048 MB，原文记为 2 GB**。
- 仅一个用户上下文就占 2 GB 昂贵显存。

</details>

---

### 题目 2：参数效率，MHA 与 MQA

> **背景**：**多查询注意力 MQA** 为省显存，让全部查询头共享**一个**键值头，而非 h 个独立 KV 头。
>
> **任务**：
> - (a) 使用上题 32 头、32 层、每头 128，4096 词元 MQA 缓存多大？[2]
> - (b) 缩小几倍？[1]

<details>
<summary><b>解答</b></summary>

**(a)**
- MHA 存 32 KV 头，MQA 每层仅 1 个。
- 原大小 2048 MB。
- 新大小 2048/32 = **64 MB**。

**(b)**
- 2048/64 = **32 倍**。
- KV 内存减少约 96%，仅看缓存容量约束可容纳更多用户。

</details>

---

译注：历史 KV 不变还依赖因果掩码等模型结构，不仅因为投影权重不变。解码仍需计算并追加新词元 K、V，通常也包含它们参与当前注意力，上文列表是简写。词不等于 token；800 词不保证 800 步。140 GB 权重需足够总显存，不能默认单卡可容纳。脊点比值不等于“149 倍等待时间”的精确分解。缓存公式为 $2LNh_{KV}d_k\times\text{每值字节}$；上题单位按二进制应为 MiB/GiB。服务规模还受计算、批处理及其他开销限制。

[← 上一章：Flash Attention](02_flash_attention.zh-CN.md) | [下一章：视觉 Transformer →](04_vision_transformers_vit.zh-CN.md)

[English](03_kv_cache_inference.md)
