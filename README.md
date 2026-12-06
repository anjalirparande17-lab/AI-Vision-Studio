# AI Vision Studio

AI Vision Studio is a computer vision web application built using Python and Streamlit. It provides AI-based image analysis through bone fracture classification and real-time street object detection.

## Features

- **Bone Fracture Classification:** Classifies bone X-ray images using a Roboflow-hosted ResNet18 model.
- **Street Object Detection:** Detects objects such as cars, people, bicycles, and other objects using YOLO.
- **Image Upload:** Upload images for object detection and classification.
- **Webcam Detection:** Capture images using a webcam for object detection.
- **User Authentication:** Sign-up and sign-in functionality.
- **Detection History:** Stores previous activities using SQLite.
- **CSV Export:** Export recorded history.

## Technologies Used

- Python
- Streamlit
- YOLO
- Roboflow
- OpenCV
- SQLite
- Pandas
- NumPy
- Scikit-learn

## Installation

1. Clone this repository:

   `git clone https://github.com/anjalirparande17-lab/AI-Vision-Studio.git`

2. Open the project folder:

   `cd AI-Vision-Studio`

3. Create a virtual environment:

   `python -m venv venv`

4. Activate it:

   `venv\Scripts\activate`

5. Install the required packages:

   `pip install -r requirements.txt`

6. Configure your Roboflow API key securely using Streamlit secrets.

7. Run the application:

   `streamlit run app.py`

## Project Purpose

This project demonstrates the use of computer vision and deep learning techniques in practical AI applications.