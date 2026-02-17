♻️ AI-Based Smart Waste Classification System
An AI-powered web application that classifies waste images and provides proper disposal guidance using a Convolutional Neural Network (CNN).
📌 Overview
The AI-Based Smart Waste Classification System helps users identify waste types through image recognition. Users upload an image of a waste item, and the system predicts the waste class, categorizes it as Recyclable, Organic, or Non-Recyclable, and provides a confidence score along with disposal suggestions.
This project demonstrates the practical application of Artificial Intelligence in sustainable waste management.
🚀 Features
Image-based waste classification using CNN
Supports multiple waste classes (plastic, paper, metal, glass, organic, etc.)
Category mapping (Recyclable / Organic / Non-Recyclable)
Confidence percentage with visual bar
Disposal suggestions
Drag-and-drop image upload
Loading spinner during prediction
Reset/Clear button
Clean and interactive UI
🧠 Tech Stack
Frontend:
HTML
CSS
JavaScript
Backend:
Python
Flask
AI / Machine Learning:
TensorFlow
Convolutional Neural Network (CNN)
NumPy
Pillow
📂 Project Structure;
project/
│
├── app.py
├── waste_model.h5
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   └── uploads/
│
└── requirements.txt
📊 How It Works
User uploads a waste image.
Image is preprocessed and resized.
CNN model predicts waste class.
Class is mapped into a category.
System displays:
Waste type
Category
Confidence percentage
Disposal suggestion
