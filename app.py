from flask import Flask, render_template, request, jsonify
from model.wordnet_model import predict_words

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    try:

        data = request.get_json()

        word1 = data['word1'].lower()
        word2 = data['word2'].lower()

        result = predict_words(word1, word2)

        return jsonify(result)

    except Exception as e:

        return jsonify({
            'error': str(e)
        })


if __name__ == '__main__':
    app.run(debug=True)