import io
import json
import os
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import models, transforms

app = Flask(__name__)
state = {}


def load():
    if "model" in state:
        return True
    if not os.path.exists("model.pth"):
        return False
    ckpt = torch.load("model.pth", map_location="cpu")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(ckpt["classes"]))
    model.load_state_dict(ckpt["state"])
    model.eval()
    state["model"] = model
    state["classes"] = ckpt["classes"]
    state["tf"] = transforms.Compose([
        transforms.Resize((ckpt["size"], ckpt["size"])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return True


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/info")
def info():
    if not os.path.exists("metrics.json"):
        return jsonify({"error": "No trained model found. Run: python train.py"}), 404
    with open("metrics.json") as f:
        return jsonify(json.load(f))


@app.route("/api/predict", methods=["POST"])
def predict():
    if not load():
        return jsonify({"error": "No trained model found. Run: python train.py"}), 404
    file = request.files.get("image")
    if file is None:
        return jsonify({"error": "No image received."}), 400
    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception:
        return jsonify({"error": "This file is not a readable image."}), 400
    x = state["tf"](img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(state["model"](x), dim=1)[0].tolist()
    results = sorted(
        ({"label": c, "prob": p} for c, p in zip(state["classes"], probs)),
        key=lambda r: r["prob"],
        reverse=True,
    )
    return jsonify({"results": results})


if __name__ == "__main__":
    app.run(debug=False)
