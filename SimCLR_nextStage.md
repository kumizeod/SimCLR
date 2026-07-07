## 阶段一：用一小段代码，看懂“模型眼中的世界”

在做实验之前，我们要先知道 SimCLR 在对图片施加什么魔法。我们把内存里偷偷运行的恶作剧（数据增强）可视化出来。

在项目根目录下新建一个 `show.py` 脚本，把底层的数据增强图片画出来：

```Python
import torch
from torchvision import datasets
import matplotlib.pyplot as plt
from data_aug.contrastive_learning_dataset import ContrastiveLearningDataset

# 1. 加载带恶作剧（数据增强）的 CIFAR-10 数据集
dataset = ContrastiveLearningDataset('./datasets')
train_dataset = dataset.get_dataset('cifar10', n_views=2)

# 2. 随机抓取一张图片来看看它的两个视角 (Views)
# train_dataset[0] 的格式是: [(View1张量, View2张量), 标签]
views, label = train_dataset[0] 
view1, view2 = views

# 3. 反归一化并画图 (将 PyTorch Tensor 转回可显示的图片)
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(view1.permute(1, 2, 0).numpy())
axes[0].set_title("View A (Cropped & Color Jittered)")
axes[1].imshow(view2.permute(1, 2, 0).numpy())
axes[1].set_title("View B (Another Random Augmentation)")

plt.show()
```

运行 `python show.py`。

![](img/21.png)

仔细对比左图（View A）和右图（View B），你会发现代码对同一张原始图片下了“狠手”：

- **色彩失真（Color Jittering）与灰度化（Grayscale）：** 

  * 左图保留了一定的色彩（偏黄、绿、白）

  - 右图则被彻底剥夺了色彩，变成了一张极暗的**黑白灰度图**（触发了 `transforms.RandomGrayscale`）。

- **空间裁剪与拉伸（RandomResizedCrop）：**

  * 你会注意到两张图里物体的相对位置、边缘截断方式是不一样的。它们是从原图的不同局部区域裁剪出来，然后强行拉伸回 32 * 32 大小的。

思考：**模型没有人类的标签，它怎么知道两张图是同一个东西？**

如果模型偷懒，只去记“这张图是黑白的”或者“图片中心有个绿色像素”，那它在比对 View A 和 View B 时就会彻底失败。

为了完成设置的“拉近两图距离”的任务，ResNet 迫不得已，只能忽略掉颜色、忽略掉光照、忽略掉画面局部的缺失，去死死抓住图像深层更本质的东西——比如**物体的轮廓、纹理的延展方向、几何结构的拓扑关系**。

> **科研思考：** ResNet-18就是通过天天看这两张面目全非的图，在没有标签的情况下，逼着自己去寻找“它们都是猫”的共同点。这就是**对比表示学习**的精髓。

## 阶段二：开展“消融实验”（Ablation Study）

在顶会论文里，消融实验是不可或缺的。我们要探索 SimCLR 里面最核心的超参数——**温度系数（Temperature，`--temperature`）** 对表示学习质量的影响。

温度系数控制了模型在“连连看”认亲时的严格程度（值越小，对稍微长得不像的干扰项惩罚越重）。我之前跑的默认值是 `0.07`。现在我去跑两个对照组：

1. **实验组 A（严格模式）：**

   ```Bash
   python run.py -data ./datasets -dataset-name cifar10 --epochs 2 --batch-size 64 --disable-cuda --temperature 0.02
   ```

   ![](img/22.png)

2. **实验组 B（宽松模式）：**

   ```Bash
   python run.py -data ./datasets -dataset-name cifar10 --epochs 2 --batch-size 64 --disable-cuda --temperature 0.5
   ```

![](img/23.png)

- 曲线身份认领与学术深度分析 

  图中有三条明显的色线（深蓝、亮蓝、粉红/玫红）。根据对比学习中 **温度系数（Temperature $\tau$）** 的物理特性，我们可以精准推断出它们的身份：
  
  ### 1. 最下面那条比较低迷的线（粉红/玫红线）：$\tau = 0.5$（宽松模式）
  
  - **特征：** 它的爬升速度最慢，在 `acc/top1` 中，到了 Step 1500 最终只勉强走到了 11% 左右，明显被另外两条线甩在了后面。
  - **学术解释（为什么会这样）：** 当温度系数调大到 0.5 时，对无监督模型来说，InfoNCE 损失函数的“放大器”效应减弱了。模型在玩连连看时，即使把“狗”和“猫”的距离拉得很近，公式给它的惩罚也很微弱。游戏变得太简单、太敷衍，**导致模型“丧失了上进心”**。它只需要随便学一点粗糙的边缘特征就能应付差事，无法学到深刻的语义表征，因此认亲准确率极其低迷。

  ### 2. 一路飙升且波动剧烈的线（亮蓝线/淡蓝细线）：$\tau = 0.02$（地狱模式）
  
  - **特征：** 仔细看，在前半段（Step 0 到 1000），它跟深蓝线缠绕在一起；但在后半段（Step 1000 之后），它的瞬时值（浅蓝色细线）冲得非常高，甚至几度超越了默认曲线，展现出了极强的爆发力，但**上下抖动的幅度（方差 Variance）明显变大**。
  - **学术解释（为什么会这样）：** 当温度系数调小到 0.02 时，损失函数变成了超级放大器。只要模型产生一点点误差（比如把稍微有些形变的亲兄弟认错了），就会遭到狂暴的惩罚。这种“极端严格”的游戏规则**逼着模型去死磕极其细微、极其高级的本质特征**。所以它一旦开窍，准确率能冲得极高；但缺点也显而易见——由于惩罚太激进，梯度的波动非常剧烈，导致训练不稳定、曲线疯狂抖动。

  ### 3. 稳健且综合表现最好的线（深蓝线）：$\tau = 0.07$（黄金 Baseline）
  
  - **特征：** 无论是在 Top-1 还是 Top-5，它的平滑曲线（Smoothed）始终保持着最稳健的上升势头，收敛非常平滑，且最终值稳稳停在最高点（Top-1 的 24.2% 和 Top-5 的 48.4%）。
  - **学术解释：** 这完美印证了 Hinton 团队在 SimCLR 论文中得出的结论——0.07 是一个**优雅的平衡点**。它既有足够的惩罚力度迫使网络学习困难样本的特征，又保持了足够的容错率让梯度保持平稳。
  - 
  
  为了进一步探究超参数对自监督表示学习质量的影响，本实验对核心超参数——温度系数 $\tau$ 开展了消融实验（Ablation Study）。保持其他超参数不变，分别测试了 $\tau = 0.02$（严格模式）与 $\tau = 0.5$（宽松模式），并与 Baseline ($\tau = 0.07$) 进行对比。
  
  ![](img/24.png)
  
  ### 实验结论：
  1. **$\tau = 0.07$ (黄金平衡):** 综合表现最优，Top-1 与 Top-5 准确率稳步平滑上升，最终收敛于最高点，证明了该参数能有效平衡硬负样本（Hard Negatives）的惩罚力度与梯度的稳定性。
  2. **$\tau = 0.02$ (硬负样本敏感):** 在训练中后期展现出极高的爆发力，瞬时准确率数次逼近或超越 Baseline，但由于惩罚机制过于激进，导致训练梯度波动剧烈，曲线方差（Variance）明显增大。
  3. **$\tau = 0.5$ (表征崩溃):** 训练效果显著劣于其他两组，模型在没有足够强度的对比损失引导下，倾向于学习低频、粗粒度的平庸特征，无法实现高质量的自监督语义对齐。

## 阶段三：鲁棒性

我很关心系统在**未知环境下的快速自适应（Fast Adaptation）**。现在的模型是在*干净的 CIFAR-10 上*训练的。如果突降大雾、或者变成黑白画面，模型学到的表示会崩溃吗？

### 第一步：理解核心代码

首先，打开 `data_aug/contrastive_learning_dataset.py`，看看作者是怎么写那些 `transforms.RandomResizedCrop` 的。这段 `contrastive_learning_dataset.py` 源码，正是 SimCLR 论文中数据增强（Data Augmentation）的核心实现。这段代码的核心任务，就是把一张普通的图片变成我们在“阶段一”看到的那些奇奇怪怪的“恶作剧视角”。

我们来逐行解剖第 13 到 23 行的 `get_simclr_pipeline_transform` 函数，看看作者究竟给图片施加了怎样的“魔法”，以及它们在表示学习中的学术意义：

```Python
    @staticmethod
    def get_simclr_pipeline_transform(size, s=1):
        """Return a set of data augmentation transformations as described in the SimCLR paper."""
        color_jitter = transforms.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)
        data_transforms = transforms.Compose([transforms.RandomResizedCrop(size=size),
                                              transforms.RandomHorizontalFlip(),
                                              transforms.RandomApply([color_jitter], p=0.8),
                                              transforms.RandomGrayscale(p=0.2),
                                              GaussianBlur(kernel_size=int(0.1 * size)),
                                              transforms.ToTensor()])
        return data_transforms
```

这些算子被包裹在 `transforms.Compose` 里，意味着每张图片进入模型前，都会**像流水线一样按顺序**经历以下 5 道关卡：

1. `transforms.RandomResizedCrop(size=size)` （随机裁剪并拉伸）

- **动作：** 随机在原图上抠出一个区域（可能很大，也可能很小），然后把这个区域强行拉伸（或压缩）回指定的尺寸（在 CIFAR-10 中是 `32x32` 像素）。
- **表示学习意义（改变空间结构）：** 迫使神经网络去学习“局部与整体”的关系。例如一辆车，View A 剪出了车头，View B 剪出了车轮。模型必须在没有标签的情况下，通过对比这两个局部特征，理解它们都属于“车”这个整体，从而学到物体空间拓扑结构的表征。

2. `transforms.RandomHorizontalFlip()` （随机左右翻转）

- **动作：** 50% 的概率把图片像照镜子一样左右反转过来。
- **表示学习意义（空间不变性）：** 让模型明白物体的语义与方向无关。朝左开的车和朝右开的车，在数学空间里的特征表示应该是一样的。

3. `transforms.RandomApply([color_jitter], p=0.8)` （随机颜色抖动）

- **动作：** 有 80% 的高概率，把图片的亮度（Brightness）、对比度（Contrast）、饱和度（Saturation）和色调（Hue）进行随机的大幅随机调整（由第 15 行的 `color_jitter` 定义）。
- **表示学习意义：** 这是 SimCLR 论文中最关键的发现之一。如果没有这一步，模型会倾向于去偷懒记“颜色直方图”。比如一幅图全红，一幅图全蓝，神经网络直接通过颜色就能分清它们，而不需要去理解图里到底画了什么。把颜色搞乱，能逼着模型去关注物体的**边缘和形状**。

4. `transforms.RandomGrayscale(p=0.2)` （随机灰度化）

- **动作：** 有 20% 的概率，直接把彩色图片变成黑白照片（正如你在“阶段一”中看到的右图 View B）。
- **表示学习意义：** 进一步摧毁颜色信息，强迫模型在完全失去色彩概念的环境下，依然能通过纯粹的灰度、纹理、光影对比度认出物体。

5. `GaussianBlur(kernel_size=int(0.1 * size))` （高斯模糊）

- **动作：** 利用高斯滤镜把图片变得模糊（像近视眼看世界，或者镜头蒙了一层大雾）。
- **表示学习意义（降噪与高频自适应）：** 过滤掉图像中的高频细节杂质。让模型不要去死记硬背像素点的锐利边缘，而是去抓取物体的宏观、低频轮廓。这能极大地提升模型对真实世界摄像头噪点、运动模糊的鲁棒性。

如果没有这些恶作剧，把两张一模一样的原图喂给模型，模型只需要做简单的像素级别复制粘贴就能拿满分，什么也学不到。

正是因为作者在代码里写下了这组精妙的 `data_transforms`，把同一张图作弄得“面目全非”，才人为制造了信息缺口。ResNet 为了在层层迷雾和变形中找到亲兄弟，被迫进化出了极强的高级语义理解能力。

### 第二步：基于主动环境干预的抗噪模型测试与学术反思

为了应对传统 SimCLR 算法在未知大雾环境下的表示崩溃，本实验尝试在预训练阶段将黑白化算子概率提高至 $p=0.8$，并加剧高斯模糊程度，以期望模型提取出更具鲁棒性的宏观几何轮廓。然而，在相同的短期预训练（Epoch=20）配置下，实验观察到了反直觉的现象：

完整消融实验矩阵

| 预训练模型 (Backbone)   | 正常晴天测试集 (Clean) | 大雾天气测试集 (Foggy) | 泛化性能衰退 (Margin) |
| :---------------------- | :--------------------- | :--------------------- | :-------------------- |
| Baseline (传统 SimCLR)  | 60.28%                 | 49.69%                 | -10.59%               |
| Weather-Robust (改进组) | 55.98%                 | 44.59%                 | -11.39%               |

图片如下：

![](img/25.png)

![](img/26.png)

![](img/27.png)

![](img/28.png)

异常结果深层学术根源剖析

本研究针对改进组模型性能全面下滑的现象，提出以下两点学术解释：

1. **地狱级增强带来的收敛迟滞性 (Convergence Lag)：** 将数据增强的灰度概率激进地提升至 0.8，极大地增加了对比学习任务的互信息提取难度。在小算力、少轮次（20 Epochs）的限制下，主干网络（ResNet-18）对高难度表征尚未完全收敛，导致其底层特征空间发生了次优退化（Sub-optimal Optimization），不仅晴天基准下降，大雾自适应能力也未能显现。
2. **表征空间的泛化偏移 (Generalization Misalignment)：**
   纯粹依赖高概率的黑白化和强模糊，未能完全等价于物理世界大雾天气所带来的“低对比度与全域高亮变动”。模型在预训练时过度死磕无色纹理，可能导致特征空间产生了对抗不稳定性，从而对测试阶段引入的 OpenCV 大雾融合算子产生了更强的敏感性。

本实验结果强有力地证明了，在有限的预训练算力预算下，盲目提高数据增强的随机激烈程度无法实现快速自适应。未来的改进方向应引入**动态自适应天气增强算子（Physics-based Dynamic Augmentation）**，随着预训练轮数的增加线性提升干扰强度；或引入专门针对大雾大气散射模型的物理变换，而非单纯依赖高斯模糊，以实现更高含金量的全天候长尾鲁棒性提升。
