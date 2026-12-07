# SPAR

**SPAR: Statistics-Guided Projection and Adaptive Refinement for Few-Step SAR Image Super-Resolution**

Official PyTorch implementation of **SPAR**, an efficient zero-shot super-resolution framework for Synthetic Aperture Radar (SAR) imagery using a frozen pretrained diffusion prior.

<!-- Optional: upload your Fig. 1 to assets/fig1.png to display the framework here -->
<!-- <p align="center">
  <img src="assets/fig1.png" width="100%" alt="Overall framework of SPAR">
</p> -->

## Overview

Pretrained denoising diffusion models enable zero-shot image super-resolution without task-specific retraining, but typically require hundreds of sampling steps. Directly reducing the step count often degrades fine ship contours and introduces artifacts across heterogeneous sea backgrounds in SAR images.

**SPAR** addresses this trade-off around a frozen noise-prediction diffusion network without adding trainable parameters:
- **Dual-Statistics Spatial Weighting**: Combines first-order intensity responses and second-order local standard deviations (SDGW) from the current denoised estimate to construct a continuous spatial regularization mask $M$.
- **In-Step Alternating Refinement**: Performs $L$ rounds of spatially weighted squared-gradient smoothing and back-projection data-consistency correction in the image domain at each diffusion step, preserving ship edges while smoothing homogeneous sea clutter without extra U-Net calls.
- **Region-Adaptive Stochasticity & Staged Sampling**: Reuses the spatial weight map $M$ to modulate pixelwise sampling stochasticity, paired with observation-guided initialization and staged predicted-noise direction switching.
- **Batched Symmetric Trajectory Ensembling**: Denoises $K=4$ symmetry-transformed trajectories in a single batch and fuses them with a final back-projection step.

## Main Results

Evaluated on 100 test images each from **SSDD** and **HRSID** under $2\times$ and $4\times$ bicubic downsampling ($\sigma_y = 0$) on a single NVIDIA RTX 4090 GPU. Using **12 batched denoiser calls** ($K=4$ trajectories per call), SPAR outperforms 198-step baselines (DDNM and EquS) while achieving a **5.4× speedup**:

| Dataset | Scale | Batched Calls ($N$) | PSNR (dB) ↑ | SSIM ↑ | ROI-PSNR (dB) ↑ | EPI ↑ | $\Delta$TCR ↓ | Time (s/img) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SSDD** | $2\times$ | 12 | 32.05 | 0.892 | 21.47 | 0.928 | 0.415 | — |
| **SSDD** | $4\times$ | 12 | **27.73** | **0.724** | **16.61** | **0.770** | **1.331** | **1.985** (5.41× faster) |
| **HRSID** | $2\times$ | 12 | **34.91** | **0.918** | **23.48** | **0.943** | **0.415** | **1.956** |
| **HRSID** | $4\times$ | 12 | **31.21** | **0.799** | **18.32** | **0.805** | 1.423 | **1.946** (5.45× faster) |

## Pretrained Model

This project uses the unconditional **ImageNet 256×256** diffusion model as the frozen generative prior.

Please download the checkpoint from [OpenAI Guided Diffusion (`256x256_diffusion_uncond.pt`)](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt) and place it in:

```text
exp/logs/imagenet/256x256_diffusion_uncond.pt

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




