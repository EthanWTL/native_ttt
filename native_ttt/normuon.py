import torch

# Five Polar Express polynomial steps, as in the original training run.
COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def orthogonalize(G):
    X = G.bfloat16()
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.mT
    X = X / (X.norm() * 1.02 + 1e-6)
    for a, b, c in COEFFS:
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tall else X


class NorMuon(torch.optim.Optimizer):
    """NorMuon for linear matrices, AdamW for the other parameter groups."""

    def __init__(self, matrices, others, lr=2e-4, momentum=0.95, beta2=0.95, betas=(0.9, 0.95),
                 weight_decay=0.01, eps=1e-8):
        groups = [dict(params=list(matrices), muon=True), dict(params=list(others), muon=False)]
        super().__init__(groups, dict(lr=lr, momentum=momentum, beta2=beta2, betas=betas,
                                      weight_decay=weight_decay, eps=eps))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                p.mul_(1 - g["lr"] * g["weight_decay"])
                if g["muon"]:
                    self.normuon(p, g)
                else:
                    self.adamw(p, g)

    def normuon(self, p, g):
        s = self.state[p]
        if not s:
            s["m"] = torch.zeros_like(p)
            s["v"] = torch.zeros_like(p[:, :1])
        s["m"].mul_(g["momentum"]).add_(p.grad)
        U = orthogonalize(s["m"]).float()
        norm = U.norm()
        s["v"].lerp_(U.square().mean(dim=1, keepdim=True), 1 - g["beta2"])
        U = U / (s["v"].sqrt() + g["eps"])
        U = U * (norm / U.norm().clamp(min=1e-8))
        p.add_(U, alpha=-g["lr"] * 0.2 * max(p.shape) ** 0.5)

    def adamw(self, p, g):
        s = self.state[p]
        if not s:
            s["step"] = 0
            s["m"] = torch.zeros_like(p)
            s["v"] = torch.zeros_like(p)
        s["step"] += 1
        b1, b2 = g["betas"]
        s["m"].lerp_(p.grad, 1 - b1)
        s["v"].lerp_(p.grad.square(), 1 - b2)
        denom = (s["v"] / (1 - b2 ** s["step"])).sqrt() + g["eps"]
        p.addcdiv_(s["m"], denom, value=-g["lr"] / (1 - b1 ** s["step"]))
