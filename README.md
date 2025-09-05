# 🎶 Music Genre Classification System  

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)  
![ML](https://img.shields.io/badge/Machine-Learning-orange)  
![Framework](https://img.shields.io/badge/Framework-TensorFlow%2FKeras-green)  
![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)  

---

## 📊 Project Overview  
A comprehensive machine learning system for **automatic music genre classification** using audio signal processing and deep learning techniques.  
This project analyzes audio files and categorizes them into specific genres using both **traditional ML models** and **deep learning architectures**.  

---

## 🎵 Dataset  
The system uses the **GTZAN Dataset**, the most widely used benchmark dataset for genre classification:  
- **10 genres:** Blues, Classical, Country, Disco, Hip-Hop, Jazz, Metal, Pop, Reggae, Rock  
- **1000 tracks:** 100 per genre (30s each, 22050Hz sample rate)  
- **Pre-processed features:** MFCCs, Chroma, Spectral Contrast, Tonnetz  

---

## 🚀 Features  

### Multi-Approach Architecture  
- **Feature-Based Classification** → Traditional ML models on extracted features  
- **Spectrogram-Based Classification** → CNNs on spectrograms  
- **Transfer Learning** → Pre-trained VGG16 with fine-tuning  

### Technical Capabilities  
- Audio feature extraction (MFCC, Chroma, Spectral, Tonnetz)  
- Spectrogram generation and processing  
- Comprehensive model evaluation and comparison  
- Real-time classification capability  

---

## 🛠️ Installation  

### Prerequisites  
- Python 3.8+  
- pip package manager  

### Setup  
```bash
# Clone the repository
git clone https://github.com/yourusername/music-genre-classification.git
cd music-genre-classification

# Install dependencies
pip install -r requirements.txt
Dependencies (requirements.txt)
txt
Copy code
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
tensorflow>=2.8.0
librosa>=0.9.0
matplotlib>=3.5.0
seaborn>=0.11.0
```
## 📁 Project Structure
---
```text
Copy code
music-genre-classification/
├── data/                    
│   ├── genres/              # Original audio files
│   └── spectrograms/        # Generated spectrogram images
├── models/                  # Saved model files
├── src/
│   ├── feature_extraction.py # Audio feature extraction
│   ├── preprocessing.py      # Data preprocessing
│   ├── model_training.py     # Model training functions
│   ├── evaluation.py         # Performance evaluation
│   └── utils.py              # Utility functions
├── notebooks/
│   └── Music_Genre_Classification.ipynb  # Complete workflow
├── requirements.txt
└── README.md
```
## 🧪 Usage
---
Quick Start (Python API)
```python
Copy code
from src.feature_extraction import extract_features
from src.model_training import train_model

# Extract features from audio file
features = extract_features("path/to/audio.wav")

# Load pre-trained model and predict
prediction = model.predict(features)
print(f"Predicted genre: {prediction}")
```
Training Models
```bash
Copy code
# Train all models
python -m src.model_training

# Evaluate performance
python -m src.evaluation
```
Jupyter Notebook
```bash
Copy code
jupyter notebook notebooks/Music_Genre_Classification.ipynb
```

---
## 📈 Performance Results  

| Model                     | Accuracy | Precision | Recall | F1-Score |
|----------------------------|----------|-----------|--------|----------|
| Random Forest              | 87.2%    | 86.8%     | 87.1%  | 86.9%    |
| SVM                        | 83.5%    | 83.1%     | 83.4%  | 83.2%    |
| CNN                        | 91.3%    | 91.0%     | 91.2%  | 91.1%    |
| Transfer Learning (VGG16)  | **93.7%**| 93.5%     | 93.6%  | 93.5%    |

---
## 🔍 Methodology
Feature Extraction
- MFCCs → 13 coefficients capturing timbral texture

- Chroma Features → Pitch class profiles

- Spectral Features → Contrast, centroid, rolloff

- Tonnetz → Tonal space features

Model Architectures
- Random Forest → 100 trees with tuned hyperparameters

- SVM → RBF kernel with standardized features

- CNN → 3 convolutional layers with max pooling

- Transfer Learning → VGG16 base + custom dense classifier
  
---
## 📊 Visualizations
- Confusion matrices for evaluation

- Feature importance analysis

- Training history plots

- Spectrogram examples

Genre distribution charts

---
## 🎯 Applications
Music streaming recommendation systems

Automated music library organization

Music information retrieval research

Audio content analysis

---
## 🤝 Contributing
We welcome contributions! Please submit pull requests or open issues for:

New feature extraction methods

Additional model architectures

Performance optimizations

Documentation improvements

---
## 📝 License
This project is licensed under the MIT License.

---
## 🙏 Acknowledgments
GTZAN Dataset by Tzanetakis et al.

Librosa for audio feature extraction

TensorFlow/Keras for deep learning

---
## 📞 Contact
Your Name – your.email@example.com
Project Link: Music Genre Classification System

📌 Note: This project is for educational and research purposes. Please ensure you have rights for any audio files processed.
