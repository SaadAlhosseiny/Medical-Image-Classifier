import json
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

DATA = "data"
SIZE = 160
EPOCHS = 15
BATCH = 16
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def run(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0
    preds, labels_all = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            guess = out.argmax(1)
            correct += (guess == y).sum().item()
            count += len(y)
            preds += guess.tolist()
            labels_all += y.tolist()
    return loss_sum / count, correct / count, preds, labels_all


def main():
    torch.manual_seed(42)
    train_tf = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    full_train = datasets.ImageFolder(DATA, train_tf)
    full_val = datasets.ImageFolder(DATA, val_tf)
    classes = full_train.classes

    gen = torch.Generator().manual_seed(42)
    idx = torch.randperm(len(full_train), generator=gen).tolist()
    cut = int(0.8 * len(idx))
    train_loader = DataLoader(Subset(full_train, idx[:cut]), batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(Subset(full_val, idx[cut:]), batch_size=BATCH)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(classes))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)

    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    best_acc, best_state = -1.0, None

    for epoch in range(1, EPOCHS + 1):
        tl, ta, _, _ = run(model, train_loader, criterion, optimizer)
        vl, va, _, _ = run(model, val_loader, criterion)
        history["train_loss"].append(round(tl, 4))
        history["train_acc"].append(round(ta, 4))
        history["val_loss"].append(round(vl, 4))
        history["val_acc"].append(round(va, 4))
        print(f"epoch {epoch:02d}  train_acc {ta:.3f}  val_acc {va:.3f}")
        if va > best_acc:
            best_acc = va
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    _, _, preds, labels = run(model, val_loader, criterion)
    matrix = [[0] * len(classes) for _ in classes]
    for t, p in zip(labels, preds):
        matrix[t][p] += 1

    torch.save({"state": best_state, "classes": classes, "size": SIZE}, "model.pth")
    with open("metrics.json", "w") as f:
        json.dump({
            "classes": classes,
            "best_val_acc": round(best_acc, 4),
            "train_size": cut,
            "val_size": len(idx) - cut,
            "history": history,
            "matrix": matrix,
        }, f)
    print("saved model.pth and metrics.json")


if __name__ == "__main__":
    main()
