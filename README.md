# SPAR

**SPAR: Statistics-Guided Projection and Adaptive Refinement for Few-Step SAR Image Super-Resolution**

Official PyTorch implementation of **SPAR**, a zero-shot super-resolution framework for Synthetic Aperture Radar (SAR) imagery built upon a frozen pretrained diffusion prior.

<!-- Optional: place your framework figure at assets/fig1.png and uncomment below -->
<!-- <p align="center">
  <img src="assets/fig1.png" width="100%" alt="Overall framework of SPAR">
</p> -->

## Overview

Pretrained denoising diffusion probabilistic models (DDPMs) enable zero-shot image super-resolution without task-specific retraining, but long reverse sampling chains incur heavy computational cost. Directly reducing the sampling steps often degrades fine ship contours and introduces artifacts across heterogeneous sea backgrounds in SAR imagery.

**SPAR** improves few-step SAR super-resolution around a frozen noise-prediction U-Net without introducing any trainable parameters:
- **Dual-Statistics Spatial Weighting**: Combines first-order intensity responses and second-order local standard deviations (SDGW) from the current denoised estimate to generate a continuous spatial weight map $M$.
- **In-Step Alternating Refinement**: Performs $L$ rounds of spatially weighted squared-gradient smoothing and back-projection data-consistency correction in the image domain at each diffusion step, preserving ship boundaries while smoothing uniform sea clutter without extra U-Net calls.
- **Region-Adaptive Stochasticity & Staged Sampling**: Reuses $M$ to regulate pixelwise sampling stochasticity, paired with observation-guided initialization and staged predicted-noise direction switching.
- **Batched Symmetric Trajectory Ensembling**: Processes $K=4$ symmetry-transformed trajectories in a single batch and fuses them at the final step with a concluding back-projection correction.

## Quantitative Results

Evaluated on 100 test images each from **SSDD** and **HRSID** under $2\times$ and $4\times$ bicubic downsampling ($\sigma_y = 0$) with the default configuration ($N=12$ batched denoiser calls, $K=4$ trajectories per call):

| Dataset | Scale | PSNR (dB) ↑ | SSIM ↑ | ROI-PSNR (dB) ↑ | ENL | EPI ↑ | 
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SSDD** | $2\times$ | 32.05 | **0.892** | 21.47 | 4.68 | **0.928** | 
| **SSDD** | $4\times$ | **27.73** | **0.724** | **16.61** | 6.43 | **0.770** | 
| **HRSID** | $2\times$ | **34.91** | **0.918** | **23.48** | 25.67 | **0.943** |
| **HRSID** | $4\times$ | **31.21** | **0.799** | **18.32** | 41.64 | **0.805** | 

*(Bold indicates the best score among all compared methods in the paper; ENL is interpreted jointly with fidelity and edge metrics.)*

## Inference Efficiency

All runtimes were measured in PyTorch on a single **NVIDIA RTX 4090 GPU**.

### Sampling Budget vs. Runtime on SSDD ($4\times$)

| Method | $N$ (Batched Calls) | Time (s/image) ↓ | Speedup | PSNR (dB) ↑ | SSIM ↑ | ROI-PSNR (dB) ↑ | EPI ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DDNM | 198 | 10.730 | 1.0× | 27.52 | 0.716 | 16.49 | 0.751 |
| EquS | 198 | 10.730 | 1.0× | 27.58 | 0.719 | 16.50 | 0.750 |
| **SPAR** | 4 | 0.833 | 12.9× | 27.54 | 0.721 | 16.41 | 0.749 |
| **SPAR** | 8 | 1.409 | 7.6× | 27.66 | 0.722 | 16.52 | 0.761 |
| **SPAR (Default)** | **12** | **1.985** | **5.4×** | **27.73** | **0.724** | **16.61** | **0.770** |
| **SPAR** | 20 | 3.140 | 3.4× | 27.70 | 0.724 | 16.57 | 0.772 |

### Runtime Comparison on HRSID ($2\times$ and $4\times$, 100 images per setting)

| Method | $2\times$ Total (s) | $2\times$ (s/image) ↓ | $4\times$ Total (s) | $4\times$ (s/image) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| DDNM (198 steps) | 1117.31 | 11.173 | 1048.85 | 10.489 |
| EquS (198 steps) | 1044.58 | 10.446 | 1060.54 | 10.605 |
| **SPAR ($N=12$, Default)** | **195.58** | **1.956** | **194.64** | **1.946** |

At $4\times$ super-resolution, SPAR achieves a **5.41×** speedup on SSDD and a **5.45×** speedup on HRSID relative to the 198-step EquS reference.

## Pretrained Model

This project uses the unconditional **ImageNet 256×256** diffusion model as the frozen generative prior.

Download the checkpoint from [OpenAI Guided Diffusion (`256x256_diffusion_uncond.pt`)](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt) and place it in:

```text
exp/logs/imagenet/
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
```text
exp/logs/imagenet/
```

In our experiments, all input images are uniformly preprocessed to 256 × 256, and 100 test images are selected from each dataset for evaluation.

<img width="2880" height="1404" alt="fig1" src="https://github.com/user-attachments/assets/81edfa65-b764-4c06-b453-3323b0d69ef5" />

**Fig. 1.** Overall framework of SPAR and its statistics-guided adaptive refinement mechanism. (a) Observation-guided initialization, symmetry-based multitrajectory denoising, refinement within each step, and final fusion. (b) Intensity and local statistics jointly define spatial weights for smoothing, back-projection correction, and regional sampling updates.

<img width="2976" height="1438" alt="fig2" src="https://github.com/user-attachments/assets/d8637848-a7ff-430c-a76b-424a62bdbee1" />

**Fig. 2.** Spatial distributions of the intensity weight, local-statistics weight, and fused regularization mask.

<img width="2080" height="1364" alt="fig3" src="https://github.com/user-attachments/assets/6db3af9b-4ba7-4c87-8a65-2930bd664e5b" />

**Fig. 3.** Reconstruction comparisons, enlarged local regions, and absolute error maps on SSDD at 2× and 4× super-resolution.

<img width="2080" height="1364" alt="fig4" src="https://github.com/user-attachments/assets/9a43cc8a-2165-4569-8f86-3bdcf0672f6e" />

**Fig. 4.** Reconstruction comparisons, enlarged local regions, and absolute error maps on HRSID at 2× and 4× super-resolution.

<img width="2080" height="788" alt="fig5" src="https://github.com/user-attachments/assets/c888d1fb-05e0-44c5-b9a6-6e8d4f5fff17" />

**Fig. 5.** Tradeoff between reconstruction fidelity, sampling budget, and runtime on SSDD at 4× super-resolution.



