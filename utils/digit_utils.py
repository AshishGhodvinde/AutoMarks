import cv2
import numpy as np
from model.cnn_model import load_or_create_model

class DigitExtractor:
    def __init__(self, model_path='model/model.h5'):
        """
        Initialize the digit extractor with CNN model.
        
        Args:
            model_path: Path to the trained CNN model
        """
        self.model = load_or_create_model(model_path)
        self.min_digit_area = 50
        self.max_digit_area = 2000
        self.min_confidence = 0.7
    
    def extract_digits_from_cell(self, cell_image):
        """
        Extract handwritten digits from a marks cell.
        
        Args:
            cell_image: Image of the marks cell
            
        Returns:
            marks_string: Extracted marks as string (e.g., "02", "05", "-")
        """
        if cell_image is None or cell_image.size == 0:
            return ""
        
        # Preprocess the cell image
        processed_cell = self._preprocess_cell(cell_image)
        
        # Check for dash (not attempted)
        if self._detect_dash(processed_cell):
            return "-"
        
        # Find digit contours
        digit_contours = self._find_digit_contours(processed_cell)
        
        if not digit_contours:
            return ""  # Empty cell
        
        # Sort contours left to right
        digit_contours = self._sort_contours_left_to_right(digit_contours)
        
        # Extract and recognize each digit
        digits = []
        confidences = []
        
        for contour in digit_contours:
            digit_image = self._extract_digit_image(processed_cell, contour)
            if digit_image is not None:
                prediction, confidence = self.model.predict_digit(digit_image)
                
                if confidence >= self.min_confidence:
                    digits.append(str(prediction))
                    confidences.append(confidence)
                else:
                    print(f"Low confidence digit: {confidence:.3f}")
        
        # Combine digits
        if digits:
            marks_string = "".join(digits)
            # Format with leading zero if needed (e.g., "2" -> "02")
            if len(marks_string) == 1 and marks_string.isdigit():
                marks_string = marks_string.zfill(2)
            return marks_string
        else:
            return ""
    
    def _preprocess_cell(self, cell_image):
        """
        Preprocess cell image for digit detection.
        
        Args:
            cell_image: Raw cell image
            
        Returns:
            processed_image: Preprocessed binary image
        """
        # Ensure grayscale
        if len(cell_image.shape) == 3:
            cell_image = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)
        
        # Enhance contrast
        cell_image = cv2.equalizeHist(cell_image)
        
        # Apply adaptive thresholding
        binary = cv2.adaptiveThreshold(
            cell_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Remove noise
        kernel = np.ones((2,2), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Invert if needed (dark digits on light background)
        if np.mean(cleaned) > 127:
            cleaned = cv2.bitwise_not(cleaned)
        
        return cleaned
    
    def _detect_dash(self, cell_image):
        """
        Detect if the cell contains a dash (indicating not attempted).
        
        Args:
            cell_image: Preprocessed cell image
            
        Returns:
            is_dash: True if dash is detected
        """
        # Look for horizontal line patterns
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
        horizontal_lines = cv2.morphologyEx(cell_image, cv2.MORPH_OPEN, horizontal_kernel)
        
        # Find contours of horizontal lines
        contours, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h
            
            # Check if it looks like a dash (wide and short)
            if aspect_ratio > 5 and w > 10 and h < 5:
                return True
        
        return False
    
    def _find_digit_contours(self, cell_image):
        """
        Find contours that might be digits.
        
        Args:
            cell_image: Preprocessed cell image
            
        Returns:
            digit_contours: List of contours that might be digits
        """
        contours, _ = cv2.findContours(cell_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        digit_contours = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area
            if self.min_digit_area < area < self.max_digit_area:
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                # Check aspect ratio (digits are typically taller than wide)
                if 0.3 < aspect_ratio < 1.5:
                    digit_contours.append(contour)
        
        return digit_contours
    
    def _sort_contours_left_to_right(self, contours):
        """
        Sort contours from left to right.
        
        Args:
            contours: List of contours
            
        Returns:
            sorted_contours: Contours sorted by x-coordinate
        """
        # Sort by x-coordinate of bounding rectangle
        return sorted(contours, key=lambda c: cv2.boundingRect(c)[0])
    
    def _extract_digit_image(self, cell_image, contour):
        """
        Extract individual digit image from contour.
        
        Args:
            cell_image: Full cell image
            contour: Contour of the digit
            
        Returns:
            digit_image: Isolated digit image
        """
        x, y, w, h = cv2.boundingRect(contour)
        
        # Add padding
        padding = 5
        x_start = max(0, x - padding)
        y_start = max(0, y - padding)
        x_end = min(cell_image.shape[1], x + w + padding)
        y_end = min(cell_image.shape[0], y + h + padding)
        
        # Extract digit
        digit_image = cell_image[y_start:y_end, x_start:x_end]
        
        # Check if we got a valid digit image
        if digit_image.size == 0:
            return None
        
        # Make it square-ish while maintaining aspect ratio
        h, w = digit_image.shape
        if h > w:
            # Add padding to width
            pad_width = (h - w) // 2
            digit_image = cv2.copyMakeBorder(
                digit_image, 0, 0, pad_width, pad_width, 
                cv2.BORDER_CONSTANT, value=0
            )
        elif w > h:
            # Add padding to height
            pad_height = (w - h) // 2
            digit_image = cv2.copyMakeBorder(
                digit_image, pad_height, pad_height, 0, 0,
                cv2.BORDER_CONSTANT, value=0
            )
        
        return digit_image
    
    def process_multiple_cells(self, cell_images):
        """
        Process multiple marks cells.
        
        Args:
            cell_images: List of cell images
            
        Returns:
            marks_list: List of extracted marks strings
        """
        marks_list = []
        
        for i, cell_image in enumerate(cell_images):
            marks = self.extract_digits_from_cell(cell_image)
            marks_list.append(marks)
            
            if marks:
                print(f"Cell {i}: Extracted marks '{marks}'")
            else:
                print(f"Cell {i}: No marks detected")
        
        return marks_list
    
    def validate_marks(self, marks_string):
        """
        Validate extracted marks string.
        
        Args:
            marks_string: Extracted marks string
            
        Returns:
            is_valid: True if marks are valid
            marks_value: Integer value of marks (if valid)
        """
        if marks_string == "-":
            return True, 0
        
        if not marks_string:
            return True, 0
        
        # Check if it's a valid number
        try:
            marks_value = int(marks_string)
            if 0 <= marks_value <= 20:
                return True, marks_value
            else:
                print(f"Warning: Marks {marks_value} out of range (0-20)")
                return False, marks_value
        except ValueError:
            print(f"Warning: Invalid marks format '{marks_string}'")
            return False, 0

def calculate_total_marks(marks_list):
    """
    Calculate total marks from a list of marks strings.
    
    Args:
        marks_list: List of marks strings (e.g., ["02", "05", "-", "01"])
        
    Returns:
        total: Total marks as integer
        valid_marks: List of valid mark values
    """
    total = 0
    valid_marks = []
    
    for marks in marks_list:
        if marks == "-" or not marks:
            valid_marks.append(0)
            continue
        
        try:
            mark_value = int(marks)
            valid_marks.append(mark_value)
            total += mark_value
        except ValueError:
            print(f"Warning: Invalid marks '{marks}' ignored in total calculation")
            valid_marks.append(0)
    
    # Check if total exceeds maximum
    if total > 20:
        print(f"Warning: Total marks {total} exceeds maximum of 20")
    
    return total, valid_marks
