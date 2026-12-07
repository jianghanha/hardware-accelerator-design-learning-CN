# 模块 7：Transformer 与 LLM 加速

欢迎来到 AI 硬件加速器设计课程的最后一个模块——**模块 7**！

在本模块中，我们从标准卷积（CNN）转向现代 AI 时代占主导地位的架构：**Transformer**。Transformer 于 2017 年首次提出，已扩展到数十亿乃至数万亿参数，催生了 GPT-4、Llama 和 Claude 等大语言模型（LLM）。

这些模型给硬件设计者带来了 CNN 时代不存在的全新且严峻的瓶颈。

## 你将学到什么

本模块涵盖 5 个核心主题：

1. **[自注意力硬件计算](01_self_attention_hardware.zh-CN.md)：**分解查询、键和值（$Q, K, V$）的矩阵乘法，理解序列长度的 $O(N^2)$ 增长为何突破传统硬件的承受能力。
2. **[Flash Attention](02_flash_attention.zh-CN.md)：**这是一种革命性的算法和硬件感知映射技术，通过分块大幅减少注意力运算中的 SRAM/DRAM 流量。
3. **[LLM 推理中的 KV 缓存](03_kv_cache_inference.zh-CN.md)：**理解自回归文本生成受存储限制的本质，以及键值（KV）缓存背后的工程实现。
4. **[视觉 Transformer（ViT）](04_vision_transformers_vit.zh-CN.md)：**Transformer 架构如何适配图像处理，以及它在硬件上与 CNN 有何不同。
5. **[LPU 与推理的未来](05_groq_lpu_and_future.zh-CN.md)：**研究 Groq 语言处理单元（LPU），了解如何用大规模 SRAM 阵列和确定性执行突破存储带宽限制。

## 先修要求

- 理解**冯·诺依曼瓶颈**和**存储墙**（模块 1、4）
- 掌握基本的**矩阵乘法硬件**与**数据流分类**（模块 4）
- 理解 **SRAM 与 DRAM 的延迟**层次（模块 2）

---

**开始吧！**前往第 1 章：[自注意力硬件](01_self_attention_hardware.zh-CN.md)。

[English](README.md)
