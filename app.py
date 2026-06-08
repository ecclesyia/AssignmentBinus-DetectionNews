from flask import Flask, request, jsonify, render_template
import pickle
import re
import string

app = Flask(__name__)

# Load model dan vectorizer
try:
    with open('model_fakeTrue_news.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
except FileNotFoundError:
    print("model atau vectorizer gada.")

def clean_text(text):
    text = text.lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub("\\W"," ",text)
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text)
    return text

# Endpoint untuk HTML
@app.route('/')
def home():
    return render_template('simple.html')

# Endpoint untuk Postman
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'Masukkan teks berita dengan key "text"'}), 400
    
    cleaned_text = clean_text(data['text'])
    text_vector = vectorizer.transform([cleaned_text])
    prediction = model.predict(text_vector)
    
    result = "Fake News (Berita hoax)" if prediction[0] == 1 else "True News (Berita asli)"
    
    return jsonify({
        'status': 'success',
        'prediction': result
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000) 