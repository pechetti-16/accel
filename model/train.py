import torch, torch.nn as nn
from torchvision import datasets, transforms

tf = transforms.Compose([transforms.ToTensor(),
                         transforms.Normalize((0.1307,), (0.3081,))])
train = datasets.MNIST("data", train=True, download=True, transform=tf)
test  = datasets.MNIST("data", train=False, download=True, transform=tf)
tl = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True)
vl = torch.utils.data.DataLoader(test, batch_size=1000)

model = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(5):
    model.train()
    for x, y in tl:
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in vl:
            correct += (model(x).argmax(1) == y).sum().item()
    print(f"epoch {epoch+1}: test accuracy {correct/len(test):.4f}")

torch.save(model.state_dict(), "model/mlp_fp32.pt")
print("saved model/mlp_fp32.pt")