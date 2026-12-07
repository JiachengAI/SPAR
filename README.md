# SPAR-
SPAR: statistics-guided adaptive refinement for few-step SAR image super-resolution
## 预训练模型

本项目采用 ImageNet 256×256 无条件扩散模型作为预训练先验。

请点击[下载预训练模型](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt)，并将下载后的模型放入：

```text
exp/logs/imagenet/
```

## 数据集

本项目在 SSDD 和 HRSID 两个 SAR 舰船数据集上进行实验。请从以下链接下载原始数据集，并按照实验设置完成图像预处理。

### SSDD

请从 [SSDD 官方仓库](https://github.com/TianwenZhang0825/Official-SSDD) 下载数据集。

将预处理后的测试图像放入：

```text
SSDD_100/
```

### HRSID

请从 [HRSID 官方仓库](https://github.com/chaozhong2010/HRSID) 下载数据集。

将预处理后的测试图像放入：

```text
HRSID_100/
```

本项目实验中将输入图像统一处理为 256 × 256，并分别选取 100 幅图像进行测试。
<img width="2880" height="1404" alt="fig1" src="https://github.com/user-attachments/assets/81edfa65-b764-4c06-b453-3323b0d69ef5" />
图1 SPAR 整体框架及统计引导自适应精修机制。(a) 观测引导初始化、多轨迹对称去噪、步内精修与末步融合；(b) 强度和局部统计共同构造空间权重，驱动加权平滑、反投影校正及区域采样更新。
<img width="2976" height="1438" alt="fig1" src="https://github.com/user-attachments/assets/d8637848-a7ff-430c-a76b-424a62bdbee1" />
图 2  强度权重、局部统计权重和融合正则化掩膜的空间分布。
<img width="2080" height="1364" alt="fig3" src="https://github.com/user-attachments/assets/6db3af9b-4ba7-4c87-8a65-2930bd664e5b" />
图 3  SSDD 在 2× 和 4× 下的重建对比、局部放大图与绝对误差图
<img width="2080" height="1364" alt="fig4" src="https://github.com/user-attachments/assets/9a43cc8a-2165-4569-8f86-3bdcf0672f6e" />
图 4  HRSID 在 2× 和 4× 下的重建对比、局部放大图与绝对误差图
<img width="2080" height="788" alt="fig5" src="https://github.com/user-attachments/assets/c888d1fb-05e0-44c5-b9a6-6e8d4f5fff17" />
图 5  SSDD 4× 任务中重建保真度、采样步数与运行时间之间的折中




