import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QLabel, QFileDialog, QVBoxLayout, QWidget, QHBoxLayout
)
from PyQt5.QtGui import QPixmap, QMovie, QFont
from PyQt5.QtCore import Qt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np

# Parameters
img_height = 150
img_width = 150
model_path = r"C:\Users\rajsh\Desktop\Breast_Cancer\breast_cancer_detection_model.h5"  # Path to your saved model

# Load the trained model
model = load_model(model_path)

class_indices = {0: "Benign", 1: "Malignant", 2: "Normal"}  # Replace with your actual classes


def predict_image(image_path):
    # Load and preprocess the image
    img = load_img(image_path, target_size=(img_height, img_width))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array /= 255.0

    # Make prediction
    predictions = model.predict(img_array)
    predicted_class = class_indices[np.argmax(predictions)]

    return predicted_class


class BreastCancerApp(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Breast Cancer Detection")
        self.setGeometry(100, 100, 600, 600)

        # Main Layout
        self.layout = QVBoxLayout()

        # Header
        self.header_label = QLabel("Breast Cancer Detection System")
        self.header_label.setStyleSheet("font-size: 24px; font-weight: bold; color: #2E86C1;")
        self.header_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.header_label)

        # Image Display Area
        self.image_label = QLabel("Select an image to start")
        self.image_label.setStyleSheet("border: 2px solid #AED6F1; background-color: #EAF2F8;")
        self.image_label.setFixedSize(400, 300)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.image_label, alignment=Qt.AlignCenter)

        # Prediction Label
        self.result_label = QLabel("Prediction: None")
        self.result_label.setStyleSheet("font-size: 18px; font-weight: bold; color: #117A65;")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.result_label)

        # Button Area
        self.button_layout = QHBoxLayout()

        self.browse_button = QPushButton("🖼️ Browse Image")
        self.browse_button.setStyleSheet(
            "font-size: 16px; padding: 8px; background-color: #2ECC71; color: white; border-radius: 8px;"
        )
        self.browse_button.clicked.connect(self.browse_image)
        self.button_layout.addWidget(self.browse_button)

        self.exit_button = QPushButton("❌ Exit")
        self.exit_button.setStyleSheet(
            "font-size: 16px; padding: 8px; background-color: #E74C3C; color: white; border-radius: 8px;"
        )
        self.exit_button.clicked.connect(self.close)
        self.button_layout.addWidget(self.exit_button)

        self.layout.addLayout(self.button_layout)

        # Animation
        self.animation_label = QLabel()
        self.animation_label.setFixedSize(100, 100)
        self.animation_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.animation_label, alignment=Qt.AlignCenter)
        self.load_animation()

        # Footer
        self.footer_label = QLabel("Developed by Raj Sharma | SJ Soft Solutions")
        self.footer_label.setStyleSheet("font-size: 12px; color: #95A5A6;")
        self.footer_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.footer_label)

        # Set Central Widget
        container = QWidget()
        container.setLayout(self.layout)
        self.setCentralWidget(container)

    def browse_image(self):
        options = QFileDialog.Options()
        options |= QFileDialog.ReadOnly
        file_path, _ = QFileDialog.getOpenFileName(self, "Select an Image", "", "Images (*.png *.jpg *.jpeg)", options=options)

        if file_path:
            self.display_image(file_path)
            prediction = predict_image(file_path)
            self.result_label.setText(f"Prediction: {prediction}")

    def display_image(self, file_path):
        pixmap = QPixmap(file_path)
        pixmap = pixmap.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(pixmap)

    def load_animation(self):
        # Load a medical-themed GIF
        gif_path = "path_to_your_medical_gif.gif"  # Replace with the path to a medical GIF
        if os.path.exists(gif_path):
            movie = QMovie(gif_path)
            self.animation_label.setMovie(movie)
            movie.start()
        else:
            self.animation_label.setText("⚕️")


# Main execution
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = BreastCancerApp()
    window.show()
    sys.exit(app.exec_())
