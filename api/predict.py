import json
from pathlib import Path
import pandas as pd
import joblib
from http.server import BaseHTTPRequestHandler

BASE = Path(__file__).parent
MODEL = joblib.load(BASE / "improved_random_forest.pkl")
DATA = pd.read_csv(BASE / "small_window_features.csv")
FEATURES = DATA.drop(columns=["Label", "Participant"])

class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/predict":
            body = json.dumps({"samples": len(DATA), "classes": sorted(DATA["Label"].unique().tolist())}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers(); self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(404); return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            index = int(payload.get("sample_index", 0))
            if index < 0 or index >= len(DATA):
                raise ValueError("Sample index is out of range")
            prediction = str(MODEL.predict(FEATURES.iloc[[index]])[0])
            actual = str(DATA.iloc[index]["Label"])
            response = {"sample_index": index, "predicted_word": prediction, "actual_word": actual,
                        "correct": prediction == actual,
                        "note": "Offline prediction from a stored 0.25-second EMG feature window. Experimental model."}
            body = json.dumps(response).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers(); self.wfile.write(body)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode()
            self.send_response(400); self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers(); self.wfile.write(body)
