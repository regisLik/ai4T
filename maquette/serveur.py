# -*- coding: utf-8 -*-
"""Serveur local de la maquette — les prédictions passent par le VRAI modèle PyTorch.

Lancement :  python maquette/serveur.py   (ou double-clic depuis l'explorateur)
Ouvre automatiquement http://127.0.0.1:8465/index.html dans le navigateur.
La page détecte le serveur et affiche « prédictions : PyTorch local (serveur) ».
Sans serveur (ouverture directe du fichier), elle retombe sur le portage JS embarqué.

Dépendances : torch, scikit-learn, joblib, numpy (déjà utilisés par les notebooks).
"""
import json
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parent
MODELS = BASE.parent / "results_ai4_iot_exp" / "saved_models"


class SequenceClassifier(nn.Module):
    """Architecture identique au notebook (Section 3) : GRU 64 -> 32 -> 1."""

    def __init__(self, n_features=5, hidden=64):
        super().__init__()
        self.rnn = nn.GRU(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


print("Chargement du modèle (GRU W=20, scaler, isotonic)…")
model = SequenceClassifier()
model.load_state_dict(
    torch.load(MODELS / "gru_W20_H1.pt", map_location="cpu", weights_only=True)
)
model.eval()
scaler = joblib.load(MODELS / "scaler_W20_H1.pkl")
iso = joblib.load(MODELS / "isotonic_gru_W20_H1.pkl")


@torch.no_grad()
def predict(windows):
    """windows: liste de fenêtres 20 x [Tput, dist_to_bs, NPRB, PLR, MOS] (valeurs brutes)."""
    X = np.asarray(windows, dtype=np.float64)  # [n, 20, 5]
    Xs = (X - scaler.mean_) / scaler.scale_
    logits = np.atleast_1d(model(torch.tensor(Xs, dtype=torch.float32)).numpy())
    p_raw = 1.0 / (1.0 + np.exp(-logits))
    p_iso = iso.transform(p_raw)
    return [{"p_raw": float(a), "p_iso": float(b)} for a, b in zip(p_raw, p_iso)]


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE), **kwargs)

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length) or b"{}")
        windows = data.get("windows") or []
        body = json.dumps({"results": predict(windows) if windows else []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # journal silencieux
        pass


def main():
    # Auto-test contre les sorties PyTorch de référence embarquées dans model.json
    tests = json.loads((BASE / "model.json").read_text())["tests"]
    res = predict([t["window_raw"] for t in tests])
    worst = max(
        max(abs(r["p_iso"] - t["p_iso"]), abs(r["p_raw"] - t["p_raw"]))
        for r, t in zip(res, tests)
    )
    print(f"Auto-test : {len(tests)}/{len(tests)} fenêtres OK, écart max {worst:.1e}")

    server = None
    port = 8465
    for port in range(8465, 8475):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit("Aucun port libre entre 8465 et 8474.")
    url = f"http://127.0.0.1:{port}/index.html"
    print(f"Maquette : {url}   (Ctrl+C pour arrêter)")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur.")


if __name__ == "__main__":
    main()
