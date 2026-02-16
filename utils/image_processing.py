import cv2
import numpy as np

def preprocess_image(image_path):
    """
    Preprocess the uploaded image for better OCR and digit recognition.
    
    Args:
        image_path: Path to the uploaded image
        
    Returns:
        preprocessed_image: Processed grayscale image
    """
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply adaptive thresholding for better text detection
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    
    # Noise removal
    kernel = np.ones((2,2), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
    
    return cleaned, gray

def enhance_contrast(image):
    """
    Enhance contrast of the image for better digit recognition.
    
    Args:
        image: Grayscale image
        
    Returns:
        enhanced_image: Contrast-enhanced image
    """
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(image)
    
    return enhanced

def remove_shadows(image):
    """
    Remove shadows from the image.
    
    Args:
        image: Grayscale image
        
    Returns:
        shadow_free_image: Image with shadows removed
    """
    # Dilate the image to get the background
    dilated_img = cv2.dilate(image, np.ones((7,7), np.uint8))
    
    # Get the background
    bg_img = cv2.medianBlur(dilated_img, 21)
    
    # Subtract background from original image
    diff_img = 255 - cv2.absdiff(image, bg_img)
    
    # Normalize the image
    norm_img = cv2.normalize(diff_img, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    
    return norm_img

def deskew_image(image):
    """
    Deskew the image if it's rotated.
    
    Args:
        image: Grayscale image
        
    Returns:
        deskewed_image: Deskewed image
    """
    # Find the coordinates of all non-zero pixels
    coords = np.column_stack(np.where(image > 0))
    
    # Calculate the minimum area rectangle that contains all coordinates
    angle = cv2.minAreaRect(coords)[-1]
    
    # The angle returned is in the range [-90, 0). Convert it to [0, 90)
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    
    # Rotate the image to deskew it
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    deskewed = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    return deskewed

def resize_image(image, max_width=800):
    """
    Resize image to a reasonable width for processing.
    
    Args:
        image: Input image
        max_width: Maximum width for the resized image
        
    Returns:
        resized_image: Resized image
    """
    height, width = image.shape[:2]
    if width > max_width:
        ratio = max_width / width
        new_height = int(height * ratio)
        resized = cv2.resize(image, (max_width, new_height), interpolation=cv2.INTER_AREA)
        return resized
    return image
