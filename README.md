\# Intelligent Cloud Seeding Decision Support System



An AI-powered weather analysis application that predicts rainfall occurrence

and estimates rainfall intensity using machine learning.



\## Project Overview



\## Application Screenshots



\### Cloud Seeding Application

!\[Cloud Seeding App](assets/screenshots/cloud-seeding-app.png.png)



\### Weather Input Interface

!\[Weather Input](assets/screenshots/cloud-seeding-app1.png.png)



\### Rainfall Prediction Results

!\[Prediction Results](assets/screenshots/cloud-seeding-app2.png.png)



This project combines machine learning and weather data analysis to support

rainfall assessment.



Users can enter weather parameters through a Streamlit interface and receive:



\- Rainfall prediction (Rain / No Rain)

\- Estimated rainfall amount

\- Rainfall intensity (Low / Moderate / High)



An image upload option is also available for displaying a cloud image.

The uploaded image is not currently used in rainfall prediction.



\## Technologies Used



\- Python

\- TensorFlow and Keras

\- Scikit-learn

\- Pandas and NumPy

\- Streamlit

\- Joblib

\- Jupyter Notebook



\## Machine Learning Models



\### 1. Rainfall Occurrence Classification

A Random Forest classifier predicts whether rainfall is likely based on

weather parameters.



\### 2. Rainfall Amount Prediction

An enhanced Random Forest regression model estimates rainfall amount.



\### 3. Cloud Image Classification

A MobileNetV2-based model was trained for seven cloud image classes.

It is not currently integrated into the rainfall prediction workflow.



\## Model Evaluation



Rainfall occurrence classifier:

\- Test accuracy: approximately 90%

\- Rain recall: 98%

\- No Rain recall: 57%



Rainfall amount regression:

\- MAE: 0.19767

\- RMSE: 0.49408

\- R²: 0.3432



Cloud image classification:

\- Validation accuracy: approximately 93.23%



These results are based on the available 2022 dataset and internal

validation/testing. They do not guarantee real-world forecast accuracy.



\## Project Structure



```text

Intelligent-Cloud-Seeding-Decision-System/

│

├── app.py

├── README.md

├── requirements.txt

├── .gitignore

├── .gitattributes

│

├── models/

│   ├── cloud\_mobilenetv2.keras

│   ├── enhanced\_rainfall\_random\_forest.pkl

│   ├── enhanced\_weather\_features.pkl

│   ├── rain\_occurrence\_classifier.pkl

│   ├── rain\_threshold.pkl

│   └── rain\_intensity\_thresholds.pkl

│

└── notebooks/

&#x20;   └── Cloud\_Seeding\_Project.ipynb

