import cv2
import numpy as np

def create_test_marksheet():
    """
    Create a simple test marksheet image for testing.
    """
    # Create a blank white image
    width, height = 800, 600
    image = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # Draw table structure
    # Horizontal lines
    for y in [100, 200, 300, 400, 500]:
        cv2.line(image, (50, y), (750, y), (0, 0, 0), 2)
    
    # Vertical lines
    for x in [50, 150, 350, 750]:
        cv2.line(image, (x, 100), (x, 500), (0, 0, 0), 2)
    
    # Additional vertical lines for sub-questions and marks
    for i in range(1, 6):
        x = 150 + i * 40
        cv2.line(image, (x, 100), (x, 500), (0, 0, 0), 1)
        x = 350 + i * 60
        cv2.line(image, (x, 100), (x, 500), (0, 0, 0), 1)
    
    # Add headers
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, 'Question', (60, 80), font, 0.7, (0, 0, 0), 2)
    cv2.putText(image, 'Sub-questions', (160, 80), font, 0.7, (0, 0, 0), 2)
    cv2.putText(image, 'Marks', (360, 80), font, 0.7, (0, 0, 0), 2)
    
    # Add question numbers
    cv2.putText(image, 'Q.1', (70, 150), font, 0.8, (0, 0, 0), 2)
    cv2.putText(image, 'Q.2', (70, 250), font, 0.8, (0, 0, 0), 2)
    cv2.putText(image, 'Q.3', (70, 350), font, 0.8, (0, 0, 0), 2)
    cv2.putText(image, 'Q.4', (70, 450), font, 0.8, (0, 0, 0), 2)
    
    # Add sub-question letters
    for i in range(6):
        letter = chr(ord('a') + i)
        x = 160 + i * 40
        cv2.putText(image, letter, (x, 150), font, 0.6, (0, 0, 0), 1)
        cv2.putText(image, letter, (x, 250), font, 0.6, (0, 0, 0), 1)
        cv2.putText(image, letter, (x, 350), font, 0.6, (0, 0, 0), 1)
        cv2.putText(image, letter, (x, 450), font, 0.6, (0, 0, 0), 1)
    
    # Add some sample marks (handwritten-style)
    marks_q1 = ['02', '01', '-', '02', '02', '01']
    marks_q2 = ['05', '-', '', '', '', '']
    marks_q3 = ['01', '02', '01', '-', '02', '01']
    marks_q4 = ['03', '02', '-', '01', '', '']
    
    # Draw marks
    for row, marks in enumerate([marks_q1, marks_q2, marks_q3, marks_q4]):
        y = 150 + row * 100
        for i, mark in enumerate(marks):
            if mark:
                x = 350 + i * 60 + 20
                cv2.putText(image, mark, (x, y), font, 0.8, (0, 0, 255), 2)
    
    # Save the image
    cv2.imwrite('test_marksheet.png', image)
    print("Test marksheet created: test_marksheet.png")

if __name__ == "__main__":
    create_test_marksheet()
