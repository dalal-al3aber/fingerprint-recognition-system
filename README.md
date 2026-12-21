# Face Recognition System

A simple face recognition project using Python and OpenCV.

## Project Idea
This project detects and recognizes faces from images using LBPH Face Recognizer.
It compares a test image with images stored in the database and finds the closest match.

## Technologies Used
- Python
- OpenCV (cv2)
- NumPy
- Pillow (PIL)

## Project Structure
Face-Recognition/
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
1. Load images from database/ folder.
2. Convert images to grayscale.
3. Detect faces using Haar Cascade.
4. Train LBPH recognizer on the database images.
5. Test with a new image and predict the person.
6. Save the result image in results/ folder.

## How to Run
pip install opencv-python numpy pillow
python main.py

## Test Cases
- Normal lighting
- Side face
- Low light
- High light / brightness
- Different person

## Results
The system was tested with different lighting conditions and face angles.
Results images are saved in the results/ folder.

## Author
Academic Researcher: Dalal Balid Al-Abir
Al-Mergib University - Faculty of Engineering - Department of Computer
