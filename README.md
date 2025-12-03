Module 2 — Object Detection using Template Matching, Convolution, and Fourier Transform
1. Overview

This repository contains the complete implementation for Module 2 of CSc 8830: Computer Vision. The objective of this assignment is to demonstrate object detection using template matching through correlation, apply Gaussian blurring using convolution, and perform image restoration using Fourier Transform techniques. The project also includes a Flask-based web application that performs automatic object detection from a local template database and selectively blurs the detected object region. All implementations are developed in Python using OpenCV and NumPy, with Flask used for web interaction.

2. Dataset

The dataset consists of 10 object templates, each captured from completely different scenes, strictly following the assignment rule that templates must not be cropped from the test images. The template images are stored in the templates_db/ directory. The evaluation scene images are stored in the dataset/ directory. The templates and scene images follow a simple numeric naming format for consistency. The dataset can be replaced with custom images as long as the same naming structure is preserved.

3. Methodology

The system performs object detection using normalized cross-correlation based template matching. Each template from the local database is matched against the scene image to detect the most likely object location. Once detected, a bounding box is created around the object.

A Gaussian blur filter is then applied to the image using convolution to generate a blurred version of the original image. After blurring, the system applies the Fourier Transform in the frequency domain to restore the original image from the blurred version using inverse filtering techniques.

In the final stage, the detected object region is selectively blurred inside the web application while keeping the background unchanged.

4. Requirements and Setup

This project requires Python version 3.7 or higher. The use of a virtual environment is recommended to avoid dependency conflicts.

To set up the environment, create and activate a virtual environment and install the required dependencies using the provided requirements.txt file.

5. Running the Application

After installing the dependencies, the Flask web application can be started by executing the app.py file. Once the server is running, the application can be accessed through a web browser at http://127.0.0.1:5000/. The web interface allows users to upload a test image, perform object detection, visualize the detected template match, and apply selective blurring to the detected object region.

6. Assignment Tasks Covered

This implementation satisfies all tasks required in Assignment 2. The project demonstrates object detection using correlation-based template matching for 10 different objects. It applies Gaussian blurring using convolution on a real image captured by the user. The blurred image is restored using Fourier Transform-based inverse filtering. Finally, a complete web-based system is developed to automatically detect objects from a local template database and blur the detected region.

7. Output and Results

All output images generated during execution are stored inside the static/output/ directory. These outputs include the template matching detection result with bounding box, the Gaussian blurred image, the Fourier restored image, and the selectively blurred detected object output.