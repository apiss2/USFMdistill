import torch
import torch.nn.functional as F


def frequency_mask(x, ratio=0.4, n_bands=7, keep_center=10, generator=None):
    B, C, H, W = x.shape
    xf = torch.fft.fft2(x.float(), norm="ortho")
    ky = torch.fft.fftfreq(H, device=x.device) * H
    kx = torch.fft.fftfreq(W, device=x.device) * W
    r = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    ring = (r / (min(H, W) / 2) * n_bands).floor().clamp(max=n_bands - 1).long()
    n_drop = int(round(ratio * n_bands))
    scores = torch.rand(B, n_bands, device=x.device, generator=generator)
    drop = torch.zeros(B, n_bands, dtype=torch.bool, device=x.device)
    if n_drop > 0:
        drop.scatter_(1, scores.topk(n_drop, dim=1).indices, True)
    stop = drop[:, ring]
    core = (ky.abs() < keep_center / 2)[:, None] & (kx.abs() < keep_center / 2)[None, :]
    stop = stop & ~core
    xf = xf * (~stop).unsqueeze(1).to(xf.real.dtype)
    return torch.fft.ifft2(xf, norm="ortho").real.to(x.dtype)


def frequency_domain_loss(pred, target, amp_weight=1.0, phase_weight=1.0, normalize_target=True, eps=1e-6):
    if normalize_target:
        target = F.layer_norm(target.permute(0, 2, 3, 1), target.shape[1:2]).permute(0, 3, 1, 2)
    fp = torch.fft.rfft2(pred.float(), norm="ortho")
    ft = torch.fft.rfft2(target.float(), norm="ortho")
    ap = torch.sqrt(fp.real**2 + fp.imag**2 + eps)
    at = torch.sqrt(ft.real**2 + ft.imag**2 + eps)
    amp = (ap - at).abs().flatten(1).mean(1)
    cosd = (fp.real * ft.real + fp.imag * ft.imag) / (ap * at)
    w = at.detach()
    phase = ((1 - cosd) * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp_min(eps)
    return amp_weight * amp + phase_weight * phase
