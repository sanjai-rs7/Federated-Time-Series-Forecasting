import torch, math
def mae(y, p):   return torch.mean(torch.abs(p - y)).item()
def mse(y, p):   return torch.mean((p - y)**2).item()
def rmse(y, p):  return math.sqrt(mse(y, p))
def mape(y, p, eps=1e-8):
    d = torch.clamp(torch.abs(y), min=eps)
    return torch.mean(torch.abs((p - y)/d)).item()
def smape(y, p, eps=1e-8):
    num = torch.abs(p - y)
    den = torch.clamp(torch.abs(y) + torch.abs(p), min=eps)/2.0
    return torch.mean(num/den).item()
