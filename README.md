🧠 SmartVision AI

CNN Image Classification + YOLOv8 Object Detection

Author: Aarohi Soni


📌 Project Overview
SmartVision AI is an end-to-end Computer Vision system that performs:
✅ Image Classification using CNN models
✅ Multi-Object Detection using YOLOv8
✅ Real-time inference via Streamlit Web Application

The application allows users to upload images and receive:
• Classification predictions
• YOLO bounding boxes
• Confidence scores
• Model comparison results

This project demonstrates a complete AI pipeline from model training to deployment.

🎯 Problem Statement
To build an intelligent vision system capable of:
• Classifying images using deep learning CNN models
• Detecting multiple objects in real time using YOLO
• Providing predictions through a user-friendly interface

📊 Dataset
COCO Dataset (Subset)
• 25 object classes
• Approximately 2500 balanced images
• Used for both classification and detection tasks

🏗 System Architecture
User Upload → CNN Classification → YOLO Detection → Streamlit Interface

🤖 Models Used
Classification Models
• VGG16
• ResNet50
• MobileNetV2
• EfficientNetB0

EfficientNetB0 was selected as the best performing model based on accuracy and speed.

Detection Model
• YOLOv8
⚙ Technology Stack
• Python
• TensorFlow / Keras
• Ultralytics YOLOv8
• Streamlit
• OpenCV
• NumPy
• Matplotlib

🧪 Key Features
✔ Multi-model image classification
✔ YOLO bounding boxes
✔ Confidence threshold slider
✔ Performance comparison
✔ Professional Streamlit UI
✔ Real-time predictions

📁 Project Structure

YOLO_App/
│
├── app.py
├── best.pt
├── report.html
├── models/
│   ├── VGG16_final.keras
│   ├── ResNet50.keras
│   ├── MobileNetV2.keras
│   ├── EfficientNetB0.keras

Model Files Note
Due to GitHub file size limits, trained CNN model files (.keras) and YOLO weights (best.pt) are not uploaded to this repository.
They were trained locally / on Google Colab and loaded during runtime.
For evaluation, models are demonstrated live via Streamlit.

📁 Project Development Workflow
This project was developed in three phases:

🔹 Phase 1 — Model Training & EDA (Google Colab)
Due to GPU requirements, all model training and exploratory data analysis were performed in Google Colab.
Includes:
• Dataset preprocessing
• Exploratory Data Analysis
• CNN model training
• Model evaluation
• Saving trained weights
Completed during Day 1–Day 3.

🔹 Phase 2 — Application Development (VS Code)
Final application was developed locally:
• Streamlit multi-page app
• CNN model integration
• YOLOv8 detection
• Performance visualization
• UI design
Completed on Day 4.

🔹 Phase 3 — Documentation & Deployment Preparation
• README creation
• Report documentation
• GitHub upload
Completed on Day 5.

🧠 Development Summary
Day 1–3: Model training & EDA (Google Colab)
Day 4: Streamlit + YOLO integration (VS Code)
Day 5: Documentation & deployment prep
This follows industry practice where training is done on cloud platforms and deployment locally.

🚀 How To Run Locally
1️⃣ Clone Repository


2️⃣ Install Dependencies
pip install tensorflow streamlit ultralytics opencv-python numpy matplotlib pillow

3️⃣ Run Application
streamlit run app.py

📊 Results
• EfficientNetB0 achieved highest classification accuracy
• YOLOv8 successfully detects multiple objects with bounding boxes
• Streamlit provides real-time predictions

✅ Deliverables
✔ Trained CNN models
✔ YOLO detection system
✔ Streamlit application
✔ HTML Project Report
✔ GitHub repository

🧩 Conclusion
SmartVision AI successfully integrates CNN-based classification with YOLO object detection into a unified real-time application.
The project demonstrates:
• End-to-end ML workflow
• Deep learning implementation
• Model deployment
• Professional UI integration
This solution can be extended for real-world applications such as surveillance, retail analytics, and smart monitoring systems.

🚀 Future Scope
• Add live webcam detection
• Improve dataset size
• Deploy on HuggingFace / cloud
• Add video processing
• Optimize inference speed

🙏 Acknowledgment
Thanks to mentors and GUVI for guidance and support.