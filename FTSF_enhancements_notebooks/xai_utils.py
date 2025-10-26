import torch
def integrated_gradients(model, inputs, baseline=None, steps=50, target=None):
    model.eval()
    if baseline is None: baseline = torch.zeros_like(inputs)
    alphas = torch.linspace(0, 1, steps).to(inputs.device)
    grads = torch.zeros_like(inputs)
    for a in alphas:
        x = baseline + a*(inputs-baseline)
        x.requires_grad_(True)
        out = model(x)
        loss = out.mean() if target is None else out[:, target[0], target[1]].mean()
        model.zero_grad(); loss.backward()
        grads = grads + x.grad.detach()
    avg = grads/steps
    return (inputs - baseline) * avg

def smoothgrad(model, inputs, noise_sigma=0.1, samples=20, target=None):
    model.eval()
    total = torch.zeros_like(inputs)
    for _ in range(samples):
        x = (inputs + torch.randn_like(inputs)*noise_sigma).clone().detach().requires_grad_(True)
        out = model(x)
        loss = out.mean() if target is None else out[:, target[0], target[1]].mean()
        model.zero_grad(); loss.backward()
        total += x.grad.detach()
    return total / samples

def lrp_epsilon_linear(model, inputs, epsilon=1e-6):
    x = inputs.clone().detach().requires_grad_(True)
    out = model(x)
    R = out.detach().mean(dim=(1,2), keepdim=True)
    s = torch.sum(R)
    model.zero_grad(); s.backward()
    rel = x.grad.detach() * x.detach()
    z = rel.abs().sum(dim=(1,2), keepdim=True) + epsilon
    return rel / z
