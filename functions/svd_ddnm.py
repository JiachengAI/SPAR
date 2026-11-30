import torch
from tqdm import tqdm
import torchvision.utils as tvu
import torchvision
import os
import numpy as np
from torchvision import transforms
import torch.nn.functional as F
class_num = 951


def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
    return a

def inverse_data_transform(x):
    x = (x + 1.0) / 2.0
    return torch.clamp(x, 0.0, 1.0)


import torch
from tqdm import tqdm


def compute_alpha(beta, t):
    """
    beta: [T]
    t: [B]
    返回 alpha_t = prod(1 - beta)
    支持 t = -1，此时 alpha = 1
    """
    beta = torch.cat([torch.zeros(1, device=beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1)
    return a.view(-1, 1, 1, 1)





def ddnm_diffusion(x, model, b, eta, A_funcs, y, cls_fn=None, classes=None, config=None):
    with torch.no_grad():

        # setup iteration variables
        skip = config.diffusion.num_diffusion_timesteps//config.time_travel.T_sampling
        n = x.size(0)
        x0_preds = []
        xs = [x]

        # generate time schedule
        times = get_schedule_jump(config.time_travel.T_sampling, 
                               config.time_travel.travel_length, 
                               config.time_travel.travel_repeat,
                              )
        time_pairs = list(zip(times[:-1], times[1:]))
        
        # reverse diffusion sampling
        for i, j in tqdm(time_pairs):
            i, j = i*skip, j*skip
            if j<0: j=-1 

            if j < i: # normal sampling 
                t = (torch.ones(n) * i).to(x.device)
                next_t = (torch.ones(n) * j).to(x.device)
                at = compute_alpha(b, t.long())
                at_next = compute_alpha(b, next_t.long())
                xt = xs[-1].to('cuda')
                if cls_fn == None:
                    et = model(xt, t)
                else:
                    classes = torch.ones(xt.size(0), dtype=torch.long, device=torch.device("cuda"))*class_num
                    et = model(xt, t, classes)
                    et = et[:, :3]
                    et = et - (1 - at).sqrt()[0, 0, 0, 0] * cls_fn(x, t, classes)

                if et.size(1) == 6:
                    et = et[:, :3]

                x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()

                x0_t_hat = x0_t - A_funcs.A_pinv(
                    A_funcs.A(x0_t.reshape(x0_t.size(0), -1)) - y.reshape(y.size(0), -1)
                ).reshape(*x0_t.size())

                c1 = (1 - at_next).sqrt() * eta
                c2 = (1 - at_next).sqrt() * ((1 - eta ** 2) ** 0.5)
                xt_next = at_next.sqrt() * x0_t_hat + c1 * torch.randn_like(x0_t) + c2 * et

                x0_preds.append(x0_t.to('cpu'))
                xs.append(xt_next.to('cpu'))
            else: # time-travel back
                next_t = (torch.ones(n) * j).to(x.device)
                at_next = compute_alpha(b, next_t.long())
                x0_t = x0_preds[-1].to('cuda')
                
                xt_next = at_next.sqrt() * x0_t + torch.randn_like(x0_t) * (1 - at_next).sqrt()

                xs.append(xt_next.to('cpu'))

    return [xs[-1]], [x0_preds[-1]]

def ddnm_EquS_diffusion(x, model, b, eta, A_funcs, y, cls_fn=None, classes=None, config=None):
    with torch.no_grad():

        # setup iteration variables
        skip = config.diffusion.num_diffusion_timesteps//config.time_travel.T_sampling
        n = x.size(0)
        x0_preds = []
        xs = [x]

        # generate time schedule
        times = get_schedule_jump(config.time_travel.T_sampling, 
                               config.time_travel.travel_length, 
                               config.time_travel.travel_repeat,
                              )
        time_pairs = list(zip(times[:-1], times[1:]))
        Tg = transforms.RandomHorizontalFlip(p=1)
        # reverse diffusion sampling
        for i, j in tqdm(time_pairs):
            i, j = i*skip, j*skip
            if j<0: j=-1 

            if j < i: # normal sampling 
                t = (torch.ones(n) * i).to(x.device)
                next_t = (torch.ones(n) * j).to(x.device)
                at = compute_alpha(b, t.long())
                at_next = compute_alpha(b, next_t.long())
                xt = xs[-1].to('cuda')

                if ((i//skip) % 2) != 1:
                    xt = Tg(xt)

                if cls_fn == None:
                    et = model(xt, t)
                else:
                    classes = torch.ones(xt.size(0), dtype=torch.long, device=torch.device("cuda"))*class_num
                    et = model(xt, t, classes)
                    et = et[:, :3]
                    et = et - (1 - at).sqrt()[0, 0, 0, 0] * cls_fn(x, t, classes)

                if et.size(1) == 6:
                    et = et[:, :3]

                x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()

                if ((i//skip) % 2) != 1:
                    x0_t = Tg(x0_t)

                

                # using guidance
                x0_t_hat = x0_t - A_funcs.A_pinv(
                    A_funcs.A(x0_t.reshape(x0_t.size(0), -1)) - y.reshape(y.size(0), -1)
                ).reshape(*x0_t.size())
                
                # ddim sampler
                c1 = (1 - at_next).sqrt() * eta
                c2 = (1 - at_next).sqrt() * ((1 - eta ** 2) ** 0.5)
                xt_next = at_next.sqrt() * x0_t_hat + c1 * torch.randn_like(x0_t) + c2 * et

                x0_preds.append(x0_t.to('cpu'))
                xs.append(xt_next.to('cpu'))
            else: # time-travel back
                next_t = (torch.ones(n) * j).to(x.device)
                at_next = compute_alpha(b, next_t.long())
                x0_t = x0_preds[-1].to('cuda')
                
                xt_next = at_next.sqrt() * x0_t + torch.randn_like(x0_t) * (1 - at_next).sqrt()

                xs.append(xt_next.to('cpu'))

    return [xs[-1]], [x0_preds[-1]]

def ddnm_SPAR_diffusion(x, model, b, eta, A_funcs, y, cls_fn=None, classes=None, config=None):
    """
    CM4IR 少步加速 + 原版 mDSAR 交替投影优化 (12 NFEs, 约 2.5~3 分钟跑完 100 张)
    """
    device = x.device
    n, C, H, W = x.shape
    K = 4

    # ==================== 可调核心参数区 ====================
    # 1) CM4IR 加速调度参数
    n_steps = 12        # 总 U-Net 步数 (10~15 步均在 3 分钟内)
    i_N = 360           # 观测热启动步数 (论文 SRx4 推荐 250~400)
    eta_ship = 0.05     # 舰船区随机度 (低 eta 对应最高 PSNR)
    eta_sea = 0.12      # 海面区随机度 (压低噪声注入，防止尾步扣分)
    xi_switch = 0.55    # 前 55% 步用 CM4IR 负噪声加速，后 45% 步平稳收敛

    # 2) 你的 mDSAR 模块核心参数 (最直接影响 PSNR/SSIM)
    ship_thresh = 0.20  # 舰船一阶强度分割阈值 (原版 0.20，可调区间 0.16 ~ 0.26)
    ship_slope = 25.0   # Sigmoid 过渡陡度 (原版 15.0，可调区间 10.0 ~ 20.0)
    sdgw_win = 3        # 二阶局部标准差窗口大小 (原版 7，可试 5 或 9)
    lambda_tv = 0.075   # 原版 SAR-TV 步长 (可调区间 0.035 ~ 0.075)
    tv_bp_iters = 4     # 每步 NFE 内交替执行 [SAR-TV -> BP 投影] 的次数 (总优化次数 = n_steps * tv_bp_iters)
    # =======================================================

    times = _build_auto_cm4ir_schedule(b, n_steps=n_steps, i_N=i_N)
    time_pairs = list(zip(times[:-1], times[1:]))

    with torch.no_grad():
        # 1. CM4IR 观测引导热启动 (Eq. 18)
        x_init = A_funcs.A_pinv(y.reshape(n, -1)).reshape(n, C, H, W).clamp(-1.0, 1.0)
        x_init_k = x_init.repeat(K, 1, 1, 1)
        y_k = y.repeat(K, 1, 1, 1)

        t_start = (torch.ones(K * n, device=device) * times[0]).long()
        at_start = compute_alpha(b, t_start)
        xt = at_start.sqrt() * x_init_k + (1.0 - at_start).sqrt() * torch.randn_like(x_init_k)

        for step_idx, (i, j) in enumerate(tqdm(time_pairs, desc="CM4IR-mDSAR-PGD")):
            t = (torch.ones(K * n, device=device) * i).long()
            next_t = (torch.ones(K * n, device=device) * j).long()
            at = compute_alpha(b, t)
            at_next = compute_alpha(b, next_t) if j >= 0 else torch.ones_like(at)

            # 4 轨迹对称视角并行去噪
            xt_aug = _apply_branch_dihedral(xt, n)
            if cls_fn is None:
                et_aug = model(xt_aug, t)
            else:
                cls_in = classes if classes is not None else torch.zeros(n, dtype=torch.long, device=device)
                cls_k = cls_in.repeat(K)
                et_aug = model(xt_aug, t, cls_k)[:, :3]
                et_aug = et_aug - (1.0 - at).sqrt()[0, 0, 0, 0] * cls_fn(xt_aug, t, cls_k)

            if et_aug.size(1) == 6:
                et_aug = et_aug[:, :3]

            et = _apply_branch_dihedral(et_aug, n)
            x0_t = ((xt - et * (1.0 - at).sqrt()) / at.sqrt()).clamp(-1.0, 1.0)

            # 2. 原版 mDSAR 双统计掩码 (完全恢复原版无指数衰减公式，彻底抑斑)
            intensity = (x0_t.mean(dim=1, keepdim=True) + 1.0) / 2.0
            mask_ship = torch.sigmoid(ship_slope * (intensity - ship_thresh))
            mask_bg = 1.0 - mask_ship
            sdgw_weight = 1.0 - _compute_sdgw(x0_t, window_size=sdgw_win)
            M_DSAR = (mask_bg * sdgw_weight).clamp(0.0, 1.0)

            # 3. 交替执行 [SAR-TV 平滑 -> BP 数据一致性投影] (在少步内复现 100 步收敛深度)
            x_curr = x0_t
            for _ in range(tv_bp_iters):
                with torch.enable_grad():
                    x_opt = x_curr.detach().requires_grad_(True)
                    diff_i = (x_opt[:, :, :, 1:] - x_opt[:, :, :, :-1]) ** 2
                    diff_j = (x_opt[:, :, 1:, :] - x_opt[:, :, :-1, :]) ** 2
                    tv_loss = torch.sum(diff_i * M_DSAR[:, :, :, :-1]) + \
                              torch.sum(diff_j * M_DSAR[:, :, :-1, :])
                    grad_tv = torch.autograd.grad(outputs=tv_loss, inputs=x_opt)[0]
                    x_tv = torch.clamp(x_curr.detach() - lambda_tv * grad_tv, -1.0, 1.0)

                # 每次 TV 后立刻做精确 BP 投影，确保平滑严格发生在零空间且不偏离观测 y
                x_curr = (x_tv - A_funcs.A_pinv(
                    A_funcs.A(x_tv.reshape(K * n, -1)) - y_k.reshape(K * n, -1)
                ).reshape(K * n, C, H, W)).clamp(-1.0, 1.0)

            x0_t_hat = x_curr

            # 4. CM4IR 反相关负估计噪声注入 + 保方差像素级 eta_map
            if j >= 0:
                progress = step_idx / max(len(time_pairs) - 1, 1)
                xi = 1.0 if progress < xi_switch else -1.0
                z_neg = -et

                eta_map = eta_ship + (eta_sea - eta_ship) * M_DSAR
                c1 = (1.0 - at_next).sqrt() * eta_map
                c2 = (1.0 - at_next).sqrt() * (1.0 - eta_map ** 2).sqrt()

                xt = at_next.sqrt() * x0_t_hat + xi * c2 * z_neg + c1 * torch.randn_like(x0_t_hat)
            else:
                # 末端 4 轨迹 MMSE 均值融合 + 终极 BP 锁定 (绝不回退拉向 A_pinv)
                x_mmse = x0_t_hat.view(K, n, C, H, W).mean(dim=0)
                x_final = (x_mmse - A_funcs.A_pinv(
                    A_funcs.A(x_mmse.reshape(n, -1)) - y.reshape(n, -1)
                ).reshape(n, C, H, W)).clamp(-1.0, 1.0)

    return [x_final.to('cpu')], [x_final.to('cpu')]





def get_schedule(timesteps, T_sampling, skip_type):

    if skip_type == "uniform":
            skip = timesteps // T_sampling
            seq = range(timesteps, 0, skip)
    elif skip_type == "quad":
        seq = (
            np.linspace(
                np.sqrt(timesteps-1), 0, T_sampling
            )
            ** 2
        )
        seq = [int(s) for s in list(seq)]

    seq.append(-1)
    return seq

# form RePaint
def get_schedule_jump(T_sampling, travel_length, travel_repeat):

    jumps = {}
    for j in range(0, T_sampling - travel_length, travel_length):
        jumps[j] = travel_repeat - 1

    t = T_sampling
    ts = []

    while t >= 1:
        t = t-1
        ts.append(t)

        if jumps.get(t, 0) > 0:
            jumps[t] = jumps[t] - 1
            for _ in range(travel_length):
                t = t + 1
                ts.append(t)

    ts.append(-1)

    _check_times(ts, -1, T_sampling)

    return ts

def _check_times(times, t_0, T_sampling):
    # Check end
    assert times[0] > times[1], (times[0], times[1])

    # Check beginning
    assert times[-1] == -1, times[-1]

    # Steplength = 1
    for t_last, t_cur in zip(times[:-1], times[1:]):
        assert abs(t_last - t_cur) == 1, (t_last, t_cur)

    # Value range
    for t in times:
        assert t >= t_0, (t, t_0)
        assert t <= T_sampling, (t, T_sampling)
