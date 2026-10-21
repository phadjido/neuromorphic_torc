"""Small self-contained PyTorch SNN experiment, with no dataset download.

We train a feed-forward LIF network with a surrogate spike gradient to
classify temporal Poisson input patterns.  One call = one independent HPO task.
This is a functional teaching/research scaffold, NOT an optimized SNN solver.
"""
import os
import time


def run_trial(config):
    # Import inside tasks to avoid initializing CUDA in the controller process.
    import torch
    from torch import nn
    import torch.nn.functional as F

    start = time.perf_counter()
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # Can only be called before interop parallelism starts.

    device_name = os.environ.get("SNN_DEVICE", "cpu").lower()
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("SNN_DEVICE=cuda requested but no CUDA GPU is visible")
    device = torch.device(device_name)

    time.sleep(1)
    seed = int(config.get("seed", 0))
    torch.manual_seed(seed)
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(seed)

    class Spike(torch.autograd.Function):
        @staticmethod
        def forward(ctx, u):
            ctx.save_for_backward(u)
            return (u > 0).to(u.dtype)

        @staticmethod
        def backward(ctx, grad_output):
            (u,) = ctx.saved_tensors
            # Smooth derivative of sigmoid(5*u) in backward only.
            p = torch.sigmoid(5.0 * u)
            return grad_output * (5.0 * p * (1.0 - p))

    class SNN(nn.Module):
        def __init__(self, features, hidden, beta):
            super().__init__()
            self.fc1 = nn.Linear(features, hidden)
            self.fc2 = nn.Linear(hidden, 2)
            self.beta = float(beta)
            self.threshold = 0.7

        def forward(self, x):
            batch, steps, _ = x.shape
            mem = x.new_zeros((batch, self.fc1.out_features))
            total_logits = x.new_zeros((batch, 2))
            total_spikes = x.new_zeros(())
            for t in range(steps):
                mem = self.beta * mem + 2.0 * self.fc1(x[:, t, :])
                spk = Spike.apply(mem - self.threshold)
                mem = mem - self.threshold * spk.detach()  # reset
                total_logits = total_logits + self.fc2(spk)
                total_spikes = total_spikes + spk.detach().sum()
            fraction = total_spikes / (batch * steps * self.fc1.out_features)
            return total_logits / steps, fraction

    features = int(config.get("features", 32))
    max_steps = int(config.get("max_steps", 32))
    steps = int(config["steps"])
    if not (1 <= steps <= max_steps):
        raise ValueError("steps must be between 1 and max_steps")
    ntrain = int(config.get("ntrain", 256))
    nval = int(config.get("nval", 128))

    # The same underlying examples are used across configurations.
    # Validation is never used for parameter updates.
    def data(n, data_seed):
        g = torch.Generator(device="cpu").manual_seed(data_seed)
        labels = torch.randint(0, 2, (n,), generator=g)
        rates = torch.full((n, features), 0.025)
        half = features // 2
        rates[:, :half] += 0.26 * (labels == 0).unsqueeze(1)
        rates[:, half:] += 0.26 * (labels == 1).unsqueeze(1)
        spikes = (torch.rand((n, max_steps, features), generator=g)
                  < rates[:, None, :]).float()
        return spikes[:, :steps, :].to(device), labels.to(device)

    xtrain, ytrain = data(ntrain, 1001)
    xval, yval = data(nval, 2002)
    model = SNN(features, int(config["hidden"]), float(config["beta"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(config["lr"]))
    batch_size = int(config.get("batch", 64))
    epochs = int(config.get("epochs", 3))

    train_start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(ntrain, device=device)
        for idx in order.split(batch_size):
            logits, _ = model(xtrain[idx])
            loss = F.cross_entropy(logits, ytrain[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits, spike_fraction = model(xval)
        accuracy = (logits.argmax(1) == yval).float().mean().item()
        val_loss = F.cross_entropy(logits, yval).item()
        spike_fraction = spike_fraction.item()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return {
        "trial": int(config["trial"]),
        "accuracy": round(accuracy, 5),
        "val_loss": round(val_loss, 5),
        "spike_fraction": round(spike_fraction, 5),
        "elapsed_s": round(elapsed, 4),
        "training_elapsed_s": round(time.perf_counter() - train_start, 4),
        "host_pid": os.getpid(),
        "device": str(device),
        "hidden": int(config["hidden"]),
        "steps": steps,
        "beta": float(config["beta"]),
        "lr": float(config["lr"]),
        "epochs": epochs,
        "seed": seed,
    }


def make_trials(count=12, base_seed=17, ntrain=256, nval=128, epochs=3):
    import random
    rng = random.Random(base_seed)
    trials = []
    for i in range(count):
        trials.append({
            "trial": i,
            "seed": 500 + i,
            "hidden": rng.choice([32, 64, 128]),
            "steps": rng.choice([8, 16, 32]),
            "beta": rng.choice([0.8, 0.9, 0.95]),
            "lr": rng.choice([0.003, 0.01]),
            "epochs": epochs,
            "ntrain": ntrain,
            "nval": nval,
            "max_steps": 32,
            "features": 32,
            "batch": 64,
        })
    return trials


def predicted_cost(config):
    """A naive scheduling proxy, not a fitted runtime model."""
    return config["steps"] * config["hidden"] * config["epochs"] * config["ntrain"]


if __name__ == "__main__":
    import json
    print(json.dumps(run_trial(make_trials(1)[0]), indent=2))
