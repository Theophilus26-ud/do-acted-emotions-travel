"""Offline Local CPU Flask Web App for F3 Dual-Head Speech Emotion Recognition."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from inference import SERPredictor

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
SAMPLES_DIR = BASE_DIR / "samples"
ALLOWED_EXTS = {".wav", ".flac", ".ogg"}

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload limit

_predictor = None
_samples_cache = None


def get_predictor() -> SERPredictor:
    global _predictor
    if _predictor is None:
        use_int8 = os.environ.get("SER_USE_INT8", "0") == "1"
        _predictor = SERPredictor(ARTIFACTS_DIR, use_int8=use_int8)
    return _predictor


def get_samples() -> list:
    global _samples_cache
    if _samples_cache is None:
        manifest_path = SAMPLES_DIR / "samples_manifest.json"
        _samples_cache = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    return _samples_cache


@app.route("/", methods=["GET"])
def index():
    predictor = get_predictor()
    return render_template(
        "index.html",
        meta=predictor.meta,
        runtime_mode="CPU (Dynamic INT8)" if predictor.use_int8 else "CPU (FP32)",
        samples=get_samples(),
    )


@app.route("/api/health", methods=["GET"])
def health():
    predictor = get_predictor()
    return jsonify({
        "status": "ok",
        "model_tag": predictor.meta["model_tag"],
        "runtime_mode": "CPU (Dynamic INT8)" if predictor.use_int8 else "CPU (FP32)",
        "emotions": predictor.emotions,
        "sample_count": len(get_samples()),
    })


@app.route("/api/samples", methods=["GET"])
def list_samples():
    blind_list = [
        {"id": s["id"], "clip_number": i, "duration_s": s["duration_s"]}
        for i, s in enumerate(get_samples(), start=1)
    ]
    return jsonify({"samples": blind_list})


@app.route("/samples/<path:filename>", methods=["GET"])
def serve_sample(filename: str):
    return send_from_directory(str(SAMPLES_DIR), filename)


@app.route("/api/predict-sample/<sample_id>", methods=["POST"])
def predict_sample(sample_id: str):
    samples = get_samples()
    match = next(((i, s) for i, s in enumerate(samples, start=1) if s["id"] == sample_id), None)
    if match is None:
        return jsonify({"error": f"Unknown sample id: {sample_id}"}), 404
    clip_num, sample = match
    clip_path = SAMPLES_DIR / sample["filename"]
    if not clip_path.exists():
        return jsonify({"error": "Sample audio file missing from samples/ directory."}), 404
    try:
        result = get_predictor().predict_file(clip_path)
        result["source"] = {
            "type": "sample",
            "title": f"Unseen Test Clip #{clip_num}",
            "filename": sample["filename"],
            "story": sample["story"],
            "audio_url": f"/samples/{sample['filename']}",
        }
        result["ground_truth"] = sample["ground_truth"]
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/predict", methods=["POST"])
def predict_upload():
    if "file" not in request.files:
        return jsonify({"error": "No audio file uploaded (expected form field 'file')."}), 400
    f = request.files["file"]
    if not f or not f.filename:
        return jsonify({"error": "Empty filename."}), 400

    safe_name = secure_filename(f.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTS:
        return jsonify({
            "error": f"Unsupported file format '{ext}'. Upload a .wav, .flac, or .ogg speech clip."
        }), 400

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            f.save(tmp)
            tmp_path = Path(tmp.name)
        result = get_predictor().predict_file(tmp_path)
        result["source"] = {"type": "upload", "title": safe_name, "filename": safe_name}
        result["ground_truth"] = None
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run local CPU Flask SER Web App")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Port number (default: 5000)")
    parser.add_argument("--int8", action="store_true", help="Enable Dynamic INT8 CPU quantization")
    args = parser.parse_args()

    if args.int8:
        os.environ["SER_USE_INT8"] = "1"

    print("Loading F3 wav2vec 2.0 model offline on CPU...")
    pred = get_predictor()
    mode = "CPU (Dynamic INT8)" if pred.use_int8 else "CPU (FP32)"
    print(f"Model ready ({mode}). Open http://{args.host}:{args.port} in your browser.")
    app.run(host=args.host, port=args.port, debug=False)
