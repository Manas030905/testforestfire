import pickle
from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


application = Flask(__name__)

app = application

ridge_model = pickle.load(open('models/ridge_model.pkl', 'rb'))
standard_scaler = pickle.load(open('models/standard_scaler.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
      temprature = float(request.form['temperature'])
      RH = float(request.form['RH'])
      Ws = float(request.form['Ws'])
      Rain = float(request.form['Rain'])
      FFMC = float(request.form['FFMC'])
      DMC = float(request.form['DMC'])
      ISI = float(request.form['ISI'])
      Classes = float(request.form['Classes'])
      Region = float(request.form['Region'])

        
      input_data = np.array([[temprature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])
      standardized_input = standard_scaler.transform(input_data)
      prediction = ridge_model.predict(standardized_input)


      return render_template('home.html', result=prediction[0])

    else:
        return render_template('home.html')



if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
