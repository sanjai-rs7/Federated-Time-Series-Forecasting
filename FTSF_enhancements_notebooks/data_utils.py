import numpy as np, torch
def synthetic_sine_dataset(n_series=10, length=2000, n_features=4, noise=0.1, seed=42):
    rng = np.random.default_rng(seed)
    X = []
    base = np.linspace(0, 20*np.pi, length)
    for _ in range(n_series):
        feats = []
        for _f in range(n_features):
            amp = rng.uniform(0.5, 1.5)
            phase = rng.uniform(0, np.pi)
            s = amp*np.sin(base + phase) + rng.normal(0, noise, size=length)
            feats.append(s)
        X.append(np.stack(feats, axis=-1))
    return np.stack(X, axis=0)  # [N, T, F]

def windowed_dataset(data, in_len=96, out_len=24, stride=1):
    N, T, F = data.shape
    Xs, Ys = [], []
    end = T - (in_len + out_len) + 1
    for n in range(N):
        for t in range(0, end, stride):
            Xs.append(data[n, t:t+in_len, :])
            Ys.append(data[n, t+in_len:t+in_len+out_len, :])
    X = torch.tensor(np.stack(Xs), dtype=torch.float32)
    Y = torch.tensor(np.stack(Ys), dtype=torch.float32)
    return X, Y
