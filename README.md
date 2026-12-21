# Fingerprint Recognition System

A fingerprint recognition project using Python, OpenCV, Harris Corner Detection and SIFT.

## Project Idea
This project detects and recognizes fingerprints using Manual Harris and SIFT features.
It compares a test fingerprint image with images stored in the database and finds the closest match.

## Technologies Used
- Python
- OpenCV (cv2)
- NumPy
- Pillow (PIL)
- Harris Corner Detection
- SIFT (Scale-Invariant Feature Transform)

## Project Structure
Fingerprint-Recognition/
- main.py
- README.md
- database/
    - person1_normal.png
    - person1_side.png
    - person1_low.png
    - person1_high.png
    - person2_1.png
- results/
    - result_person1.png
    - result_low_light.png
    - result_high_light.png

## How It Works
1. Load fingerprint images from database/ folder.
2. Convert images to grayscale.
3. Detect keypoints using Harris Corner Detection.
4. Extract features using SIFT.
5. Match features between test image and database images using BFMatcher.
6. Predict the person with the highest number of good matches.
7. Save the result image in results/ folder.

## How to Run
pip install opencv-python numpy pillow
python main.py

## Test Cases
- Normal fingerprint
- Side / rotated fingerprint
- Low quality / low light
- High brightness
- Different person

## Results
The system was tested with different fingerprint conditions and angles.
Results images are saved in the results/ folder.

## Author
Academic Researcher: Dalal Balid Al-Abir
Al-Mergib University - Faculty of Engineering - Department of Computer
