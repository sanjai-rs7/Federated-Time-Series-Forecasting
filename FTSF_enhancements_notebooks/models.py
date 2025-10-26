import torch, math
import torch.nn as nn
import torch.nn.functional as F

# ---------- Baselines ----------
class LSTMForecaster(nn.Module):
    def __init__(self, in_dim, hidden=128, num_layers=2, out_horizon=24):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden, out_horizon*in_dim)
        self.in_dim, self.out_h = in_dim, out_horizon
    def forward(self, x):
        h, _ = self.lstm(x)
        y = self.head(h[:, -1, :])
        return y.view(x.size(0), self.out_h, self.in_dim)

class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, d=1, drop=0.0):
        super().__init__()
        pad = (k-1)*d
        self.c1 = nn.Conv1d(in_ch, out_ch, k, padding=pad, dilation=d)
        self.c2 = nn.Conv1d(out_ch, out_ch, k, padding=pad, dilation=d)
        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch!=out_ch else nn.Identity()
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        y = F.relu(self.c1(x)); y = self.drop(y)
        y = F.relu(self.c2(y)); y = self.drop(y)
        r = self.down(x)
        return F.relu(y[..., :r.size(-1)] + r)

class TCNForecaster(nn.Module):
    def __init__(self, in_dim, channels=[64,64,64], k=3, drop=0.0, out_horizon=24):
        super().__init__()
        layers, C = [], in_dim
        for i, Ch in enumerate(channels):
            layers.append(TemporalBlock(C, Ch, k=k, d=2**i, drop=drop))
            C = Ch
        self.net = nn.Sequential(*layers)
        self.proj = nn.Conv1d(C, in_dim*out_horizon, 1)
        self.in_dim, self.out_h = in_dim, out_horizon
    def forward(self, x):
        h = self.net(x.transpose(1,2))
        y = self.proj(h)[..., -1]
        return y.view(x.size(0), self.out_h, self.in_dim)

# ---------- Compact Transformer ----------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2)*(-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos*div); pe[:, 1::2] = torch.cos(pos*div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):  # [B, T, D]
        return x + self.pe[:, :x.size(1), :]

class TinyTransformer(nn.Module):
    def __init__(self, in_dim, d_model=128, nhead=4, num_layers=2, out_horizon=24):
        super().__init__()
        self.inp = nn.Linear(in_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, out_horizon*in_dim)
        self.in_dim, self.out_h = in_dim, out_horizon
    def forward(self, x):
        z = self.pos(self.inp(x))
        h = self.enc(z)
        y = self.head(h[:, -1, :])
        return y.view(x.size(0), self.out_h, self.in_dim)

# ---------- Tiny N-BEATS style ----------
class NBeatsBlock(nn.Module):
    def __init__(self, in_len, in_dim, width=256, theta=128, out_horizon=24):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_len*in_dim, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, theta), nn.ReLU()
        )
        self.back = nn.Linear(theta, in_len*in_dim)
        self.fore = nn.Linear(theta, out_horizon*in_dim)
        self.in_len, self.in_dim, self.out_h = in_len, in_dim, out_horizon
    def forward(self, x):
        B = x.size(0)
        h = self.fc(x.reshape(B, -1))
        return self.back(h).view(B, self.in_len, self.in_dim), self.fore(h).view(B, self.out_h, self.in_dim)

class TinyNBeats(nn.Module):
    def __init__(self, in_len, in_dim, stacks=2, width=256, theta=128, out_horizon=24):
        super().__init__()
        self.blocks = nn.ModuleList([NBeatsBlock(in_len, in_dim, width, theta, out_horizon) for _ in range(stacks)])
    def forward(self, x):
        res, out = x, 0
        for b in self.blocks:
            back, fore = b(res)
            res = res - back
            out = out + fore
        return out

# ---------- Novel: SpectralPatchMixer (SPM) ----------
class SpectralPatchMixer(nn.Module):
    """FFT gating + token/channel mixing."""
    def __init__(self, in_dim, in_len, out_horizon=24, n_bands=16, token_mlp=128, ch_mlp=128):
        super().__init__()
        self.in_dim, self.in_len, self.out_h, self.n_bands = in_dim, in_len, out_horizon, n_bands
        self.band_proj = nn.Linear(n_bands, n_bands, bias=False)
        self.token_mlp = nn.Sequential(nn.Linear(in_len, token_mlp), nn.GELU(), nn.Linear(token_mlp, in_len))
        self.ch_mlp = nn.Sequential(nn.Linear(in_dim, ch_mlp), nn.GELU(), nn.Linear(ch_mlp, in_dim))
        self.head = nn.Linear(in_dim*in_len, out_horizon*in_dim)

    def _bandpool(self, Xf):
        B, T, F = Xf.shape
        splits = torch.chunk(Xf, self.n_bands, dim=1)
        pooled = [s.abs().mean(dim=1) for s in splits]
        return torch.stack(pooled, dim=-1)  # [B, F, n_bands]

    def forward(self, x):  # [B, in_len, in_dim]
        xt = self.token_mlp(x.transpose(1,2)).transpose(1,2)
        xc = self.ch_mlp(xt)
        Xf = torch.fft.rfft(xc, dim=1)           # [B, Tspec, F]
        bands = self._bandpool(Xf)                # [B, F, n_bands]
        gate = torch.sigmoid(self.band_proj(bands))
        Tspec = Xf.size(1); band_len = max(1, Tspec // self.n_bands)
        tiles = []
        for b in range(self.n_bands):
            g = gate[:, :, b].unsqueeze(1).repeat(1, band_len, 1)
            tiles.append(g)
        Gt = torch.cat(tiles, dim=1)[:, :Tspec, :]  # [B, Tspec, F]
        Xg = Xf * (Gt + 1e-6)
        xg = torch.fft.irfft(Xg, n=self.in_len, dim=1)
        y = self.head(xg.view(x.size(0), -1)).view(x.size(0), self.out_h, self.in_dim)
        return y
