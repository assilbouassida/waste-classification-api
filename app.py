import io
import os
import torch
import clip
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

labels = [
    "a photo of plastic waste, plastic bottle, or plastic container",
    "a photo of glass waste, glass bottle, or glass jar",
    "a photo of metal waste, aluminum can, or tin can",
    "a photo of paper or cardboard waste, box, or newspaper",
    "a photo of organic waste, food waste, or biological waste",
    "a photo of battery, electronic waste, cable, or phone component"
]

poubelle_map = {
    0: {'matiere': 'Plastique', 'poubelle': '🟨 POUBELLE JAUNE', 'action': 'Tri Sélectif / Plastique'},
    1: {'matiere': 'Verre', 'poubelle': '🟩 POUBELLE VERTE', 'action': 'Conteneur Verre'},
    2: {'matiere': 'Métal', 'poubelle': '⬛ POUBELLE GRISE', 'action': 'Tri Sélectif / Métaux'},
    3: {'matiere': 'Papier/Carton', 'poubelle': '🟦 POUBELLE BLEUE', 'action': 'Recyclage Papier'},
    4: {'matiere': 'Organique', 'poubelle': '🤎 POUBELLE BRUNE', 'action': 'Compost / Déchets Bio'},
    5: {'matiere': 'Électronique/Batterie', 'poubelle': '🔴 BAC DEEE', 'action': 'Déchèterie / Point DEEE'}
}

text_tokens = clip.tokenize(labels).to(device)

@app.route('/', methods=['GET'])
def home():
    return jsonify({"status": "online", "message": "API REST Waste Classification (CLIP OpenAI)"})

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'Aucune image envoyée'}), 400
    
    file = request.files['file']
    try:
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        processed_image = preprocess(image).unsqueeze(0).to(device)

        with torch.no_grad():
            logits_per_image, _ = model(processed_image, text_tokens)
            probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]

        best_idx = int(probs.argmax())
        confidence = float(probs[best_idx] * 100)
        res_info = poubelle_map[best_idx]

        return jsonify({
            'success': True,
            'matiere': res_info['matiere'],
            'poubelle': res_info['poubelle'],
            'action': res_info['action'],
            'confidence': round(confidence, 2)
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)