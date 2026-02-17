from flask import Flask, render_template, request
import os
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

model = load_model('waste_model.h5')

classes = [
    'cardboard',
    'glass',
    'metal',
    'organic',
    'paper',
    'plastic',
    'trash'
]

CATEGORY_MAP = {
    'cardboard': 'Recyclable',
    'paper': 'Recyclable',
    'plastic': 'Recyclable',
    'metal': 'Recyclable',
    'glass': 'Non-Recyclable',
    'trash': 'Non-Recyclable',
    'organic': 'Organic'
}

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = ""
    category = ""
    category_class = ""
    confidence = ""
    image_path = ""
    suggestion = ""

    if request.method == 'POST':
        file = request.files['image']
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            image_path = filepath

            image = Image.open(filepath).convert("RGB").resize((150,150))
            img_array = np.array(image) / 255.0
            img_array = img_array.reshape(1,150,150,3)

            preds = model.predict(img_array)[0]
            pred_index = np.argmax(preds)

            prediction = classes[pred_index].title()
            category = CATEGORY_MAP[classes[pred_index]]
            confidence = f"{preds[pred_index] * 100:.2f}%"

            # NORMALIZED CSS CLASS (IMPORTANT FIX)
            if category == "Recyclable":
                category_class = "recyclable"
                suggestion = "♻️ Dispose in a recycling bin. Clean the item before disposal."
            elif category == "Organic":
                category_class = "organic"
                suggestion = "🍌 Suitable for composting or biodegradable waste bin."
            else:
                category_class = "nonrecyclable"
                suggestion = "🗑️ Dispose in general waste bin. Do not mix with recyclables."

    return render_template(
        'index.html',
        prediction=prediction,
        category=category,
        category_class=category_class,
        confidence=confidence,
        image_path=image_path,
        suggestion=suggestion
    )

if __name__ == '__main__':
    app.run(debug=True)
