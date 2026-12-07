# AI、ML 与深度学习分类

> **学习目标**
> - 区分人工智能、机器学习、深度学习与大语言模型
> - 理解三大核心学习范式：监督学习、无监督学习和强化学习
> - 了解实践中支撑各范式的库与工具
> - 理解从经典机器学习到现代 LLM 的发展轨迹

---

## 1. AI 的层次结构

人工智能并非单一技术，而是一个嵌套的层次结构，其中的领域越来越专门化。理解各部分的位置，是设计正确硬件的必要前提。

```mermaid
graph TB
    AI["🧠 Artificial Intelligence<br/>(Broadest scope: any machine<br/>that mimics human cognition)"]
    ML["📊 Machine Learning<br/>(Systems that learn from data<br/>without explicit programming)"]
    DL["🔬 Deep Learning<br/>(Neural networks with<br/>multiple layers)"]
    LLM["💬 Large Language Models<br/>(Transformers with billions<br/>of parameters)"]
    
    AI --> ML --> DL --> LLM
    
    style AI fill:#FF9800,color:#fff
    style ML fill:#4CAF50,color:#fff
    style DL fill:#2196F3,color:#fff
    style LLM fill:#9C27B0,color:#fff
```

### AI（人工智能）
范围最广。凡是表现出我们称为“智能”的行为的系统，例如下棋、识别语音、驾驶汽车，都属于这一范畴。AI 包括基于规则的系统、专家系统和统计方法。

### ML（机器学习）
AI 的子集，系统**从数据中学习规律**，而非遵循手工编写的规则。无需写出“像素是绿色且形状圆就是西瓜”，机器学习系统通过观察数千个例子学会识别西瓜。

### 深度学习（DL）
机器学习的子集，使用**多层神经网络**，因此称为“深度”。这些网络可以自动发现数据中的复杂特征。经典机器学习算法（决策树、SVM、K-Means 等）需要人工特征工程，而深度学习自动学习特征。

### 大语言模型（LLM）
深度学习领域的新前沿。GPT、BERT 和 LLaMA 等模型使用具有数十亿参数的 **Transformer 架构**理解和生成人类语言。它们推动了当前 AI 革命，但也需要庞大的计算资源。

> **对硬件的影响**：沿此层次深入（ML → DL → LLM），计算需求呈指数式增长。这正是专用硬件加速器存在的原因。

---

## 2. 三种学习范式

每种机器学习算法都可以归入三种学习范式之一。它们有不同计算模式，因此硬件需求也不同。

### 2.1 监督学习

监督学习的训练数据同时包含**输入和正确答案**（标签）。

**类比**：如同使用附答案的课本学习。每道练习题是输入，正确答案是标签。通过对照答案并调整理解来学习。

```mermaid
flowchart LR
    subgraph Training["Training Phase"]
        D["📦 Labeled Dataset<br/>(Image → Label)"] --> M["🧠 Model"]
        M --> P["Prediction"]
        P --> L["📉 Loss<br/>(Error)"]
        L -->|"Adjust weights"| M
    end
    
    subgraph Inference["Inference Phase"]
        NI["🆕 New Image"] --> TM["Trained Model"] --> R["✅ Result:<br/>Mango (98%)"]
    end
    
    style D fill:#4CAF50,color:#fff
    style R fill:#2196F3,color:#fff
```

**工作方式**：
1. 收集（输入、标签）数据对，例如 10,000 张分别标注为“芒果”“苹果”“梨”的水果图片
2. 将每张图片输入模型，产生预测
3. 比较预测与正确标签，计算误差（损失）
4. 调整模型内部参数（权重），减少误差
5. 重复多个 **epoch**（每个 epoch 遍历完整数据集一次）

**常见算法**：线性回归、逻辑回归、SVM、决策树、CNN、Transformer

**硬件模式**：训练时计算量大（数百万次权重更新），推理时计算量适中

### 2.2 无监督学习

无监督学习的训练数据**没有标签**。算法必须自己发现规律和结构。

**类比**：给你一盒 1,000 枚混杂纽扣，让你“按合理方式整理”。没有人告诉你类别，你根据颜色、尺寸、形状和材料自行发现分类方法。

```mermaid
flowchart LR
    D["📦 Unlabeled Data<br/>(Images only)"] --> A["🔍 Algorithm<br/>(Find patterns)"]
    A --> C1["Cluster 1: 🐱 Cats"]
    A --> C2["Cluster 2: 🐶 Dogs"]
    A --> C3["Cluster 3: 🐦 Birds"]
    
    style D fill:#FF9800,color:#fff
    style C1 fill:#E91E63,color:#fff
    style C2 fill:#4CAF50,color:#fff
    style C3 fill:#2196F3,color:#fff
```

**工作方式**（以聚类为例）：
1. 算法检查每个数据点的特征（耳朵形状、尾巴长度、身体大小）
2. 发现某些点彼此之间比与其他点**更相似**
3. 将相似点组成**簇**
4. 新数据点到来时，检查它离哪个簇最近

**常见算法**：K-Means 聚类、PCA、自编码器、GAN

**硬件模式**：大量距离计算（许多减法、乘法、比较），迭代至收敛

### 2.3 强化学习（RL）

强化学习中，**智能体**与**环境**交互，采取行动，并根据结果获得**奖励或惩罚**。

**类比**：如同训狗。不是给狗一本正确行为课本（监督），也不是让它发现类别（无监督），而是让它尝试坐下、打滚、跳跃，对好行为给零食，对坏行为纠正。久而久之，它学会最优策略。

```mermaid
flowchart LR
    Agent["🤖 Agent"] -->|"Action"| Env["🌍 Environment"]
    Env -->|"State + Reward"| Agent
    
    style Agent fill:#9C27B0,color:#fff
    style Env fill:#4CAF50,color:#fff
```

**工作方式**：
1. 智能体观察环境当前的**状态**
2. 根据当前策略选择一个**动作**
3. 环境转移至新状态，并提供**奖励**或惩罚
4. 智能体更新策略，使长期累计奖励最大化

**常见算法**：Q-Learning、深度 Q 网络（DQN）、PPO、A3C

**硬件模式**：包含大量推理步骤的序贯决策；常常要求训练与推理同时进行

---

## 3. ImageNet 时刻：深度学习为何胜出

AI 硬件历史与 2012 年的一件关键事件密不可分。

**ImageNet 大规模视觉识别挑战赛（ILSVRC）**要求参赛团队建立模型，将图像分为 1,000 类。指标为 **Top-5 错误率**，即正确标签没有出现在模型前五个猜测中的比例。

| 年份 | 最佳模型 | 错误率 | 说明 |
|:---|:---|:---|:---|
| 2010 | 人工设计特征 | ~28% | 传统计算机视觉 |
| 2011 | 改进特征 | ~25% | 小幅改进 |
| **2012** | **AlexNet** | **16.4%** | ⚡ 深层 CNN，实现巨大飞跃 |
| 2013 | ZFNet | 11.7% | 改良 CNN 架构 |
| 2014 | GoogLeNet / VGG | 6.7% | 更深的网络 |
| 2015 | ResNet | 3.6% | 152 层，使用跳跃连接 |
| 2017 | SENet | 2.3% | **超越人类准确率水平（错误率 5.1%）** |

**2012 年从 25% 降至 16.4% 是开启深度学习革命的顿悟时刻。**AlexNet 表明，在 GPU 上训练的深层神经网络可以大幅超越人工设计的方法。

> **硬件联系**：GPU 促成了 AlexNet 的成功。但随着模型加深（VGG 为 1.38 亿参数、ResNet-152 为 6,000 万参数），GPU 也开始吃力，从而催生了专用 AI 加速器的需求。

---

## 4. 从 CNN 到 LLM：硬件挑战不断增大

从简单分类器发展到大语言模型，推动了计算需求的指数式增长：

```mermaid
graph LR
    A["LeNet (1998)<br/>60K params"] --> B["AlexNet (2012)<br/>60M params"]
    B --> C["VGG-16 (2014)<br/>138M params"]
    C --> D["BERT (2018)<br/>110M params"]
    D --> E["GPT-2 (2019)<br/>1.5B params"]
    E --> F["GPT-4 (2023)<br/>~1.7T params"]
    
    style A fill:#81C784,color:#000
    style B fill:#66BB6A,color:#fff
    style C fill:#FFA726,color:#fff
    style D fill:#EF5350,color:#fff
    style E fill:#AB47BC,color:#fff
    style F fill:#7E57C2,color:#fff
```

| 模型 | 参数量 | 每次推理 FLOPs | 年份 |
|:---|:---|:---|:---|
| LeNet-5 | 60K | ~0.4M | 1998 |
| AlexNet | 60M | ~720M | 2012 |
| VGG-16 | 138M | ~15.5B | 2014 |
| BERT-base | 110M | ~22B | 2018 |
| GPT-2 | 1.5B | ~350B | 2019 |

> **要点**：理解如何为 GPT 级模型设计硬件，就拥有为各种 AI 工作负载构建加速器的基础能力。这也是本教程的发展路线。

---

## 5. 代码示例：实践中的监督学习与无监督学习

```python
# Supervised Learning: Image Classification
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load labeled dataset (images of digits 0-9)
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data, digits.target, test_size=0.2, random_state=42
)

# Train a supervised classifier
clf = SVC(kernel='rbf')
clf.fit(X_train, y_train)  # Learning from labeled data

# Inference
predictions = clf.predict(X_test)
print(f"Supervised Accuracy: {accuracy_score(y_test, predictions):.2%}")
# Output: ~98.6% accuracy


# Unsupervised Learning: Clustering (no labels used!)
from sklearn.cluster import KMeans
import numpy as np

# Same data, but we throw away the labels
kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
kmeans.fit(digits.data)  # No labels provided!

# Check what clusters were discovered
print(f"Cluster centers shape: {kmeans.cluster_centers_.shape}")
print(f"Discovered {len(np.unique(kmeans.labels_))} clusters")
# The algorithm discovers 10 natural groupings — one per digit
```

---

## 核心要点

- **AI ⊃ ML ⊃ DL ⊃ LLM**，每深入一层计算需求都会增加
- **监督学习**使用有标签的数据（输入与答案），最常用于分类
- **无监督学习**无需标签发现规律，用于聚类与降维
- **强化学习**通过奖励/惩罚下的试错来学习
- **2012 年 ImageNet 时刻**证明了深度学习的优势，开启 GPU 驱动的 AI 时代
- 模型复杂度在 25 年间从 60K 增至 1.7T 参数，硬件必须跟上

---

## 练习题

### 题目 1：选择学习范式

> **背景**：你是精准农业初创公司 *AgriVision* 的 AI 架构师，有三个独立项目：
>
> - **项目 A**：利用 50,000 张有标签图像，将无人机拍摄的作物图像分类为“健康”“患病”或“有虫害”
> - **项目 B**：根据顾客购买模式，为农资商店划分市场群体，没有预先定义的类别
> - **项目 C**：训练自主喷洒无人机穿越农田，只向患病植物喷药，并从试飞中学习
>
> **任务**：
> - (a) 为每个项目选择合适的学习范式，简述理由。[3]
> - (b) 哪个项目训练时需要最多计算资源？为什么？[2]

<details>
<summary><b>解答</b></summary>

**(a)**
- **项目 A**：**监督学习**，数据有标签，且有 3 个已知类别。CNN 分类器用（图像、标签）对训练。
- **项目 B**：**无监督学习**，没有预定义类别。K-Means 或层次聚类可从购买数据发现自然顾客群体。
- **项目 C**：**强化学习**，无人机智能体须通过与农田环境交互学习最优导航和喷药策略。正确喷洒获得奖励，漏喷或浪费农药受到惩罚。

**(b)** **项目 C**（强化学习）计算量最大，原因如下：
- 训练时需要运行推理，无人机必须实时决策
- 训练涉及数千个试验回合，每回合包含数百次顺序决策
- 模型必须同时学习感知（视觉）和行动（导航）
- 项目 A 计算量也较大，但按固定批次处理数据；项目 B 对表格数据运行 K-Means，计算量较轻

</details>

### 题目 2：估算硬件需求

> **背景**：*VisionCore Technologies* 正评估把 VGG-16 模型（1.38 亿参数，每次推理 155 亿 FLOPs）部署到不同硬件平台，用于以 25 FPS 处理 1080p 视频的实时监控系统。
>
> **已知**：
> - 每帧需要一次完整模型推理
> - 可选平台及峰值性能：
>   - 平台 A：2 TOPS、5W
>   - 平台 B：50 TOPS、30W
>   - 平台 C：275 TOPS、60W
>
> **任务**：
> - (a) 计算维持 25 FPS 所需的最低 TOPS。[1]
> - (b) 哪些平台满足实时要求？展示计算。[2]
> - (c) 计算各平台的能效（GOPS/Watt）。哪个最高？[2]

<details>
<summary><b>解答</b></summary>

**(a)** 最低 TOPS：
- 每帧 15.5B FLOPs × 每秒 25 帧 = 387.5 GFLOPs/秒 = **0.3875 TOPS**

**(b)** 平台评估：
- 平台 A：2 TOPS > 0.3875 TOPS ✅，可维持 25 FPS
- 平台 B：50 TOPS > 0.3875 TOPS ✅，轻松满足要求
- 平台 C：275 TOPS > 0.3875 TOPS ✅，远超要求
- **三者均能满足计算需求**，即使 2 TOPS 也是最低需求的约 5 倍。

**(c)** 能效：
- 平台 A：2,000 GOPS ÷ 5W = **400 GOPS/W**
- 平台 B：50,000 GOPS ÷ 30W = **1,667 GOPS/W**
- 平台 C：275,000 GOPS ÷ 60W = **4,583 GOPS/W**

平台 C 的原始 GOPS/W 最高，但它消耗 60W，不适合电池部署。对于本应用，**平台 A** 的实际效率最好：仅 5W 就满足计算需求，可获得最长电池续航。

</details>

---

译注：原文所示 GPT-4 约 1.7T 参数不是公开确认的规格；此处保留原文说法。AI 的学习方法并不只限于上述三类，图表的模型规模和推理运算量也应结合具体模型版本、输入尺寸及计数口径理解。峰值 TOPS 不保证实际吞吐量。

[English](02_ai_ml_dl_taxonomy.md)
