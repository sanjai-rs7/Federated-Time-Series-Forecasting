import copy, torch
def fedavg(server_model, client_states, weights=None):
    with torch.no_grad():
        agg = {k: torch.zeros_like(v) for k,v in server_model.state_dict().items()}
        if weights is None: weights = [1.0/len(client_states)]*len(client_states)
        for w, st in zip(weights, client_states):
            for k in agg: agg[k] += w*st[k]
        server_model.load_state_dict(agg)

def fedprox_local_update(model, data_loader, loss_fn, lr=1e-3, epochs=1, mu=0.0, server_state=None, device='cpu'):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if mu>0 and server_state is None:
        server_state = copy.deepcopy(model.state_dict())
    model.train()
    for _ in range(epochs):
        for xb, yb in data_loader:
            xb, yb = xb.to(device), yb.to(device)
            y = model(xb); loss = loss_fn(y, yb)
            if mu>0:
                prox = 0.0
                for (name, p) in model.named_parameters():
                    prox += torch.sum((p - server_state[name])**2)
                loss = loss + (mu/2.0)*prox
            opt.zero_grad(); loss.backward(); opt.step()
    return copy.deepcopy(model.state_dict())

def _flat(state): return torch.cat([p.reshape(-1) for p in state.values()])

def grad_cosine(u, v, eps=1e-8):
    uu, vv = _flat(u), _flat(v)
    return (torch.dot(uu, vv)/(torch.norm(uu)*torch.norm(vv) + eps)).item()

def drift_aware_weights(server_state, client_states):
    sims = [max(0.0, grad_cosine(server_state, st)) for st in client_states]
    s = sum(sims)
    return [1.0/len(sims)]*len(sims) if s==0 else [v/s for v in sims]
