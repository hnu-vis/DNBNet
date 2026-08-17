import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.density_projection import LearnableTimeKDE


class TTKMN(nn.Module):
    """K-Gaussian kernel pooling over time (per variable)."""
    def __init__(self, K: int = 4):
        super().__init__()
        self.K = K
        self.output_dim = K + 1
        self.c          = nn.Parameter(torch.linspace(0, 1, K))   # centres
        self.log_alpha  = nn.Parameter(torch.zeros(K))             # log σ
        self.gate       = nn.Parameter(torch.zeros(K))             # kernel gates

    def forward(self, t, x, m, density=None):
        """
        t, x, m : (B*, L, 1)
        →        (B*, K + 1)
        """
        alpha = self.log_alpha.exp() + 1e-6                       # (K,)
        td    = t - self.c.view(1, 1, self.K)                     # (B*,L,K)
        w     = torch.exp(-0.5 * td**2 / alpha.view(1,1,self.K)**2) * m
        if density is not None:
            w = w / density
        a     = w / (w.sum(1, keepdim=True) + 1e-8)               # attention
        h     = torch.einsum('blk,bld->bk', a, x)                 # (B*,K)
        h     = h * torch.sigmoid(self.gate)                      # gated
        flag  = (m.sum(1) > 0).float()                            # (B*,1)
        return torch.cat([h, flag], -1)                           # (B*,K+1)
    


class CDF_TTKMN(nn.Module):
    """K-Gaussian kernel pooling over CDF of time (per variable)."""
    def __init__(self, K: int = 4):
        super().__init__()
        self.K = K
        self.output_dim = K + 1
        self.c          = nn.Parameter(torch.linspace(0, 1, K))   # centres
        self.log_alpha  = nn.Parameter(torch.zeros(K))            # log σ for kernel attention
        self.log_h   = nn.Parameter(torch.full((1,), 0.1))        # log h for CDF
        self.gate       = nn.Parameter(torch.zeros(K))            # kernel gates

    def compute_cdf(self, t, m):
        h = self.log_h.exp() + 1e-6                                           # (1,)
        pair_mask = m * m.transpose(-1, -2)                                   # (B*,L,L)
        u = (t - t.transpose(-1, -2)) / (math.sqrt(2) * h)                    # (B*,L,L)
        cdf_terms = 0.5 * (1 + torch.erf(u)) * pair_mask                      # (B*,L,L)
        denom = pair_mask.sum(dim=-1, keepdim=True).clamp_min(1e-8)           # (B*,L,1)
        CDF_t = cdf_terms.sum(dim=-1, keepdim=True) / denom                   # (B*,L,1)
        return CDF_t * m                                                      # (B*,L,1)

    def forward(self, t, x, m, density=None):
        """
        t, x, m : (B*, L, 1)
        →        (B*, K + 1)
        """
        CDF_t = self.compute_cdf(t, m)                                        # (B*,L,1)
        alpha = self.log_alpha.exp() + 1e-6                                   # (K,)
        td    = CDF_t - self.c.view(1, 1, self.K)                             # (B*,L,K)
        w     = torch.exp(-0.5 * td**2 / alpha.view(1,1,self.K)**2) * m       # (B*,L,K)
        if density is not None:
            w = w / density
        a     = w / (w.sum(1, keepdim=True) + 1e-8)                           # attention
        d     = torch.einsum('blk,bld->bk', a, x)                             # (B*,K)
        d     = d * torch.sigmoid(self.gate)                                  # gated
        flag  = (m.sum(1) > 0).float()                                        # (B*,1)
        return torch.cat([d, flag], -1)                                       # (B*,K+1)


class DualTTKMN(nn.Module):
    """Concatenate kernel features from raw time and CDF-reparameterized time."""
    def __init__(self, K: int = 4):
        super().__init__()
        self.K = K
        self.output_dim = 2 * K + 1
        self.time_branch = TTKMN(K)
        self.cdf_branch = CDF_TTKMN(K)

    def forward(self, t, x, m, density=None):
        time_feat = self.time_branch(t, x, m, density=density)
        cdf_feat = self.cdf_branch(t, x, m, density=density)
        return torch.cat([time_feat[:, :-1], cdf_feat[:, :-1], time_feat[:, -1:]], -1)


class GatedDualTTKMN(nn.Module):
    """Fuse raw-time and CDF-time kernel features with a learnable gate."""
    def __init__(self, K: int = 4):
        super().__init__()
        self.K = K
        self.output_dim = K + 1
        self.time_branch = TTKMN(K)
        self.cdf_branch = CDF_TTKMN(K)
        self.gate_proj = nn.Linear(2 * K, K)

    def compute_gate(self, time_h, cdf_h):
        gate_input = torch.cat([time_h, cdf_h], -1)
        return torch.sigmoid(self.gate_proj(gate_input))

    def forward_with_details(self, t, x, m, density=None):
        time_feat = self.time_branch(t, x, m, density=density)
        cdf_feat = self.cdf_branch(t, x, m, density=density)
        time_h = time_feat[:, :-1]
        cdf_h = cdf_feat[:, :-1]
        gate = self.compute_gate(time_h, cdf_h)
        fused_h = gate * time_h + (1.0 - gate) * cdf_h
        flag = torch.maximum(time_feat[:, -1:], cdf_feat[:, -1:])
        return {
            "time_h": time_h,
            "cdf_h": cdf_h,
            "gate": gate,
            "fused_h": fused_h,
            "flag": flag,
        }

    def forward(self, t, x, m, density=None):
        out = self.forward_with_details(t, x, m, density=density)
        return torch.cat([out["fused_h"], out["flag"]], -1)


 
class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe  = torch.zeros(max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))               # (1,L,d)

    def forward(self, x):                                         # (B,L,d)
        return x + self.pe[:, :x.size(1)]




def rff(x, W, b):
    proj = torch.einsum('bhmd,hdR->bhmR', x, W) + b.unsqueeze(0).unsqueeze(2)
    return (torch.cat([torch.cos(proj), torch.sin(proj)], -1) /
            math.sqrt(proj.size(-1)))

class FreqLinearAttention(nn.Module):
    def __init__(self, dim, heads=8, r=64):
        super().__init__()
        assert dim % heads == 0
        self.h, self.d, self.r = heads, dim // heads, r
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

        scale = 1.0 / math.sqrt(self.d)
        self.W = nn.Parameter(torch.randn(self.h, self.d, r // 2) * scale)
        self.b = nn.Parameter(2 * math.pi * torch.rand(self.h, r // 2))

    def forward(self, x):                                         # (B,M,D)
        B, M, D = x.shape
        fx = torch.fft.rfft(x, norm='forward')                    # (B,M,D/2+1)
        fx = torch.view_as_real(fx)                               # (B,M,D/2+1,2)
        fx = torch.cat((fx[..., 0], -fx[..., 1]), -1)[..., :D]    # (B,M,D)

        def split(t):                                             # → (B,h,M,d)
            return t.view(B, M, self.h, self.d).transpose(1, 2)
        q, k, v = map(split, (self.q(fx), self.k(fx), self.v(fx)))

        phi_q, phi_k = rff(q, self.W, self.b), rff(k, self.W, self.b)
        K_sum  = phi_k.sum(2)                                     # (B,h,R)
        KV_sum = torch.einsum('bhmr,bhmd->bhrd', phi_k, v)        # (B,h,R,d)
        out = torch.einsum('bhmr,bhrd->bhmd', phi_q, KV_sum) / \
              (torch.einsum('bhmr,bhr->bhm', phi_q, K_sum)
               .unsqueeze(-1) + 1e-6)
        out = out.transpose(1, 2).reshape(B, M, D)                # (B,M,D)
        out = self.proj(out)

        r, i = torch.chunk(out, 2, -1)
        return torch.fft.irfft(torch.complex(r, -i), n=D,
                               norm='forward')


class FreqBlock(nn.Module):
    def __init__(self, dim, heads=8, mlp_ratio=4., r=64):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = FreqLinearAttention(dim, heads, r)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(True),
                                 nn.Linear(hidden, dim))

    def forward(self, x):                                         # (B,N,D)
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))



class KAFNet(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.N   = args.ndim
        self.K   = args.K
        self.hid = args.hid_dim
        self.te = args.te_dim
        self.preconvdim = args.preconvdim
        self.time_kernel = getattr(args, "time_kernel", "ttkmn").lower()
        self.use_density_projection = bool(getattr(args, "use_density_projection", False))


        kernel_map = {
            "ttkmn": TTKMN,
            "cdf_ttkmn": CDF_TTKMN,
            "dual_ttkmn": DualTTKMN,
            "gated_dual_ttkmn": GatedDualTTKMN,
        }
        if self.time_kernel not in kernel_map:
            raise ValueError(
                f"Unknown time kernel: {self.time_kernel}. "
                f"Available: {', '.join(kernel_map.keys())}"
            )
        self.intra        = kernel_map[self.time_kernel](self.K)
        self.time_density = (
            LearnableTimeKDE(
                n_vars=self.N,
                bandwidth_init=getattr(args, "density_kde_bandwidth_init", 0.05),
                min_bandwidth=getattr(args, "density_kde_min_bandwidth", 1e-3),
                density_floor=getattr(args, "density_kde_density_floor", 1e-4),
            )
            if self.use_density_projection
            else None
        )
        self.te_proj1d    = nn.Linear(self.te, 1)

        self.pos          = PositionalEncoding(self.hid, max_len=self.N)
        self.blocks       = nn.ModuleList([FreqBlock(self.hid,
                                                     heads=args.nhead,
                                                     mlp_ratio=4.,
                                                     r=64)
                                            for _ in range(args.nlayer)])

        self.feat_proj    = nn.Linear(self.intra.output_dim, self.hid)
        self.var_agg      = nn.Linear(self.hid, self.hid)
        self.te_per_sin = nn.Linear(1, (self.te - 1) // 2)
        self.te_per_cos = nn.Linear(1, self.te - 1 - ((self.te - 1) // 2))
        self.pre_conv = nn.Sequential(
            nn.Conv1d(1, self.preconvdim, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv1d(self.preconvdim, 1, kernel_size=1)
        )

        self.decoder      = nn.Sequential(
            nn.Linear(self.hid + self.te, self.hid), nn.ReLU(True),
            nn.Linear(self.hid, self.hid),           nn.ReLU(True),
            nn.Linear(self.hid, 1)
        )

        self.te_scale = nn.Linear(1, 1)
        self.te_per   = nn.Linear(1, self.te - 1)

    # ---------- time embedding ----------
    def _TE(self, t):
        return torch.cat([
            self.te_scale(t),
            torch.sin(self.te_per_sin(t)),
            torch.cos(self.te_per_cos(t))
        ], -1)

    # ---------- forward ----------
    def forecasting(self, tp_pred, X, tp_true, mask=None):
        B, L, N = X.shape
        mask = torch.ones_like(X) if mask is None else mask
         
        
        
        tp_true = tp_true[..., None].repeat(1, 1, N) if tp_true.dim() == 2 else tp_true
        tp_pred = tp_pred[..., None]                 if tp_pred.dim() == 2 else tp_pred

        
        
        Xf = X.transpose(1, 2).reshape(-1, 1, L)         # (B*N,1,L)
        Xf = self.pre_conv(Xf)           # (B*N,L,1)
        Xf = Xf.transpose(1, 2)
        Tf = tp_true.permute(0, 2, 1).reshape(-1, L, 1)

        Tf_min = Tf.min(dim=1, keepdim=True)[0]
        Tf_max = Tf.max(dim=1, keepdim=True)[0]
        Tf_normalized = (Tf - Tf_min) / (Tf_max - Tf_min + 1e-8)


        Mf = mask.permute(0, 2, 1).reshape(-1, L, 1)
        density = None
        if self.use_density_projection:
            var_index = (
                torch.arange(N, device=X.device)
                .view(1, N)
                .expand(B, N)
                .reshape(B * N)
            )
            density = self.time_density(Tf_normalized, Mf, var_index=var_index)

        te  = self._TE(Tf)                               # (B*N,L,te)
        Xf_enh = Xf + self.te_proj1d(te)                 
        
        
        z   = self.intra(Tf_normalized, Xf_enh, Mf, density=density)      # (B*N,K+1)
        z   = self.feat_proj(z).view(B, N, self.hid)     # (B,N,hid)

        
        
        z   = self.pos(z)
        for blk in self.blocks:
            z = blk(z)
        z   = self.var_agg(z).transpose(1, 2)            # (B,hid,N)

        
        
        Lp  = tp_pred.shape[1]
        h   = z.unsqueeze(2).repeat(1, 1, Lp, 1)         # (B,hid,Lp,N)
        h   = h.permute(0, 3, 2, 1)                      # (B,N,Lp,hid)

        te_p = self._TE(tp_pred).unsqueeze(1).repeat(1, N, 1, 1)   # (B,N,Lp,te)

        y    = torch.cat([h, te_p], -1)            # (B,N,Lp,hid+te)
        y    = self.decoder(y).squeeze(-1)         # (B,N,Lp)

        return y.unsqueeze(0).permute(0, 1, 3, 2)  # (1,B,Lp,N)

    def forward(self, tp_pred, X, tp_true, mask=None):
        return self.forecasting(tp_pred, X, tp_true, mask)
