import json, numpy as np, torch
from torchvision import datasets

sd = torch.load("model/mlp_fp32.pt")
W1 = sd["1.weight"].numpy().astype(np.float32)   # (64, 784)
b1 = sd["1.bias"].numpy().astype(np.float32)
W2 = sd["3.weight"].numpy().astype(np.float32)   # (10, 64)
b2 = sd["3.bias"].numpy().astype(np.float32)

def load(train):
    d = datasets.MNIST("data", train=train, download=True)
    x = d.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    x = ((x - 0.1307) / 0.3081).astype(np.float32)
    return x, d.targets.numpy()

Xtr, _ = load(True)
Xte, yte = load(False)

# float reference accuracy
def float_logits(X):
    h = np.maximum(X @ W1.T + b1, 0)
    return h @ W2.T + b2
print("FP32 accuracy:", (float_logits(Xte).argmax(1) == yte).mean())

# symmetric per-tensor scales (zero point = 0)
sx  = np.float32(np.abs(Xtr).max() / 127)
sw1 = np.float32(np.abs(W1).max() / 127)
sw2 = np.float32(np.abs(W2).max() / 127)
hcal = np.maximum(Xtr[:5000] @ W1.T + b1, 0)
sh  = np.float32(hcal.max() / 127)

q8 = lambda a, s: np.clip(np.rint(a / s), -127, 127).astype(np.int8)
Xq  = q8(Xte, sx)
W1q = q8(W1, sw1); W2q = q8(W2, sw2)
b1q = np.rint(b1 / (sx * sw1)).astype(np.int32)
b2q = np.rint(b2 / (sh * sw2)).astype(np.int32)
m1  = np.float32(sx * sw1 / sh)        # requantization multiplier

def int_logits(Xq):
    acc1 = Xq.astype(np.int32) @ W1q.T.astype(np.int32) + b1q
    acc1 = np.maximum(acc1, 0)
    h = np.clip(np.rint(acc1.astype(np.float32) * m1), 0, 127).astype(np.int8)
    return h.astype(np.int32) @ W2q.T.astype(np.int32) + b2q

logits = int_logits(Xq)
print("INT8 accuracy:", (logits.argmax(1) == yte).mean())

# export for the C code (row-major, little endian)
W1q.tofile("export/w1.bin"); b1q.tofile("export/b1.bin")
W2q.tofile("export/w2.bin"); b2q.tofile("export/b2.bin")
np.array([m1], dtype=np.float32).tofile("export/m1.bin")
Xq.tofile("export/test_x_q.bin")
yte.astype(np.uint8).tofile("export/test_y.bin")
logits.astype(np.int32).tofile("export/ref_logits.bin")
json.dump({"sx": float(sx), "sw1": float(sw1), "sh": float(sh),
           "sw2": float(sw2), "m1": float(m1)}, open("export/params.json", "w"), indent=2)
print("exported to export/")
