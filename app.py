from flask import Flask, render_template, request, jsonify
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
from sklearn.cluster import KMeans

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

encoder = None
feature_columns = None
benign_embeddings = None
threshold = None
kmeans = None


# ---------------- MODEL ---------------- #
class Encoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256)
        )

    def forward(self, x):
        return self.net(x)


# ---------------- DANGER LEVEL ---------------- #
def get_danger_level(score):
    if score > 0.75:
        return "Critical"
    elif score > 0.60:
        return "High"
    elif score > 0.45:
        return "Medium"
    else:
        return "Low"


# ---------------- LOAD MODEL ---------------- #
def load_model():
    global encoder, feature_columns, benign_embeddings, threshold, kmeans

    with open("feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)

    encoder = Encoder(len(feature_columns)).to(device)
    encoder.load_state_dict(torch.load("encoder_model.pth", map_location=device))
    encoder.eval()

    # fallback embeddings (temporary)
    benign_embeddings = np.random.rand(1000, 256)
    benign_embeddings /= np.linalg.norm(benign_embeddings, axis=1, keepdims=True)

    with open("threshold.pkl", "rb") as f:
        threshold = pickle.load(f)

    # clustering model
    kmeans = KMeans(n_clusters=5, random_state=42)

    print("✅ Model Loaded Successfully")


# ---------------- EMBEDDINGS ---------------- #
def compute_embeddings(X):
    with torch.no_grad():
        X = torch.tensor(X, dtype=torch.float32).to(device)
        emb = encoder(X)
        emb = F.normalize(emb, dim=1).cpu().numpy()
    return emb


# ---------------- SCORES ---------------- #
def compute_scores(emb):
    scores = []
    for e in emb:
        sim = np.dot(benign_embeddings, e)
        scores.append(1 - np.max(sim))
    return np.array(scores)


# ---------------- CLUSTER → ATTACK ---------------- #
def map_cluster_to_attack(cluster_id):
    mapping = {
        0: "DDoS-like",
        1: "Botnet-like",
        2: "PortScan-like",
        3: "BruteForce-like",
        4: "Injection-like",
        5: "Infilteration",
        6: "SQL Injection",
        7: "SSH-Bruteforce"
    }
    return mapping.get(cluster_id, "Unknown")


# ---------------- ROUTES ---------------- #
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'})

    path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(path)

    try:
        df = pd.read_csv(path)

        # -------- FEATURE MATCH -------- #
        missing_cols = [col for col in feature_columns if col not in df.columns]
        if missing_cols:
            return jsonify({'error': f'Missing columns: {missing_cols[:5]}'})

        df = df[feature_columns]

        # -------- CLEAN -------- #
        df = df.replace([np.inf, -np.inf], 0).fillna(0)

        X = df.values
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

        # -------- MODEL -------- #
        embeddings = compute_embeddings(X)
        cluster_labels = kmeans.fit_predict(embeddings)
        scores = compute_scores(embeddings)
        preds = scores > threshold

        total = len(scores)
        attacks = int(np.sum(preds))
        benign = total - attacks

        # ---------------- FIXED: FULL ATTACK DISTRIBUTION ---------------- #
        attack_counts = {}

        for i in range(len(scores)):
            if preds[i]:  # count only attacks
                attack_type = map_cluster_to_attack(cluster_labels[i])
                attack_counts[attack_type] = attack_counts.get(attack_type, 0) + 1

        # ---------------- TOP THREATS ---------------- #
        top_idx = np.argsort(scores)[-10:][::-1]
        threats = []

        for i in top_idx:
            attack_type = map_cluster_to_attack(cluster_labels[i])

            threats.append({
                "index": int(i),
                "score": float(scores[i]),
                "attack_type": attack_type,
                "danger": get_danger_level(scores[i]),
                "prediction": "Attack" if preds[i] else "Benign"
            })

        os.remove(path)

        return jsonify({
            "success": True,
            "results": {
                "total_packets": total,
                "attacks_detected": attacks,
                "benign_traffic": benign,
                "attack_rate": round(attacks / total * 100, 2),
                "threats": threats,
                "attack_distribution": attack_counts
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)})


# ---------------- MAIN ---------------- #
if __name__ == "__main__":
    load_model()
    app.run(debug=True)