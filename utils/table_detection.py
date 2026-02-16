import cv2
import numpy as np

def detect_table_structure(image):
    """
    Detect table structure and extract cells.
    
    Args:
        image: Preprocessed binary image
        
    Returns:
        cells: List of cell coordinates and their contents
    """
    # Find contours
    contours, hierarchy = cv2.findContours(image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours to find table cells
    cells = []
    min_cell_area = 500  # Minimum area for a cell
    max_cell_area = 50000  # Maximum area for a cell
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_cell_area < area < max_cell_area:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Check aspect ratio (cells are typically rectangular)
            aspect_ratio = w / h
            if 0.5 < aspect_ratio < 3.0:  # Reasonable aspect ratio for table cells
                cells.append({
                    'contour': contour,
                    'bbox': (x, y, w, h),
                    'area': area
                })
    
    return cells

def extract_fixed_layout_cells(image):
    """
    Extract cells assuming a fixed table layout (more reliable for this use case).
    
    Args:
        image: Preprocessed image
        
    Returns:
        cell_regions: Dictionary containing different cell types
    """
    height, width = image.shape
    
    # Define expected regions based on typical marksheet layout
    # These values can be adjusted based on actual marksheet format
    regions = {
        'questions': [],
        'subquestions': [],
        'marks': []
    }
    
    # Try multiple layout strategies
    strategies = [
        # Strategy 1: Standard layout (original)
        {
            'question_region': (0, width * 0.15),
            'subquestion_region': (width * 0.15, width * 0.6),
            'marks_region': (width * 0.6, width)
        },
        # Strategy 2: Compact layout
        {
            'question_region': (0, width * 0.2),
            'subquestion_region': (width * 0.2, width * 0.5),
            'marks_region': (width * 0.5, width)
        },
        # Strategy 3: Wide layout
        {
            'question_region': (0, width * 0.1),
            'subquestion_region': (width * 0.1, width * 0.4),
            'marks_region': (width * 0.4, width)
        }
    ]
    
    # Try each strategy until one works
    for strategy_idx, strategy in enumerate(strategies):
        print(f"Trying layout strategy {strategy_idx + 1}...")
        
        question_region = strategy['question_region']
        subquestion_region = strategy['subquestion_region']
        marks_region = strategy['marks_region']
        
        # Detect horizontal lines to separate rows
        horizontal_lines = detect_horizontal_lines(image)
        
        # If no horizontal lines found, create default rows
        if len(horizontal_lines) < 2:
            print("No horizontal lines detected, creating default rows...")
            # Create default row divisions (assuming 3-5 questions)
            num_rows = 4  # Default to 4 rows
            horizontal_lines = []
            row_height = height // (num_rows + 1)
            for i in range(1, num_rows + 1):
                horizontal_lines.append(i * row_height)
        
        if len(horizontal_lines) > 1:
            # Sort lines by y-coordinate
            horizontal_lines.sort()
            
            # Clear previous regions
            regions['questions'] = []
            regions['subquestions'] = []
            regions['marks'] = []
            
            # Extract cells between horizontal lines
            for i in range(len(horizontal_lines) - 1):
                y1 = horizontal_lines[i]
                y2 = horizontal_lines[i + 1]
                
                if y2 - y1 > 15:  # Minimum row height (reduced)
                    # Question number cell
                    q_x1, q_x2 = question_region
                    regions['questions'].append((q_x1, y1, q_x2 - q_x1, y2 - y1))
                    
                    # Sub-question cells (6 sub-questions per question)
                    sub_width = (subquestion_region[1] - subquestion_region[0]) // 6
                    for j in range(6):
                        sub_x1 = subquestion_region[0] + j * sub_width
                        sub_x2 = sub_x1 + sub_width
                        regions['subquestions'].append((sub_x1, y1, sub_x2 - sub_x1, y2 - y1))
                    
                    # Marks cells (6 marks per question)
                    mark_width = (marks_region[1] - marks_region[0]) // 6
                    for j in range(6):
                        mark_x1 = marks_region[0] + j * mark_width
                        mark_x2 = mark_x1 + mark_width
                        regions['marks'].append((mark_x1, y1, mark_x2 - mark_x1, y2 - y1))
            
            # Check if we got reasonable results
            if len(regions['questions']) >= 2:  # At least 2 questions detected
                print(f"Strategy {strategy_idx + 1} worked! Found {len(regions['questions'])} questions")
                return regions
            else:
                print(f"Strategy {strategy_idx + 1} didn't work well, trying next...")
    
    # If all strategies fail, create a basic grid
    print("All strategies failed, creating basic grid layout...")
    return create_basic_grid_layout(image)

def create_basic_grid_layout(image):
    """
    Create a basic grid layout as fallback.
    
    Args:
        image: Preprocessed image
        
    Returns:
        regions: Dictionary with basic grid regions
    """
    height, width = image.shape
    
    regions = {
        'questions': [],
        'subquestions': [],
        'marks': []
    }
    
    # Create a simple 3x8 grid (3 columns, 8 rows including header)
    num_rows = 4  # 4 question rows
    col_width = width // 3
    row_height = height // (num_rows + 1)
    
    # Skip first row (header) and process remaining rows
    for row in range(1, num_rows + 1):
        y1 = row * row_height
        y2 = min((row + 1) * row_height, height)
        
        # Question column
        regions['questions'].append((0, y1, col_width, y2 - y1))
        
        # Sub-questions column (split into 6 parts)
        sub_col_start = col_width
        sub_col_width = col_width // 6
        for j in range(6):
            sub_x1 = sub_col_start + j * sub_col_width
            regions['subquestions'].append((sub_x1, y1, sub_col_width, y2 - y1))
        
        # Marks column (split into 6 parts)
        marks_col_start = col_width * 2
        marks_col_width = col_width // 6
        for j in range(6):
            marks_x1 = marks_col_start + j * marks_col_width
            regions['marks'].append((marks_x1, y1, marks_col_width, y2 - y1))
    
    print(f"Created basic grid with {len(regions['questions'])} rows")
    return regions

def detect_horizontal_lines(image):
    """
    Detect horizontal lines in the table structure.
    
    Args:
        image: Binary image
        
    Returns:
        lines: List of y-coordinates of horizontal lines
    """
    lines = []
    
    # Try multiple kernel sizes for better detection
    kernel_sizes = [(30, 1), (40, 1), (50, 1), (60, 1)]
    
    for kernel_size in kernel_sizes:
        # Use morphological operations to detect horizontal lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        horizontal_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, horizontal_kernel)
        
        # Find contours of horizontal lines
        contours, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Check if it's a horizontal line (width > height)
            min_width = 30  # Reduced minimum width
            aspect_ratio = w / max(h, 1)
            
            if w > min_width and aspect_ratio > 3 and h < 10:  # More lenient conditions
                lines.append(y)
    
    # If still no lines found, try projection method
    if len(lines) < 2:
        lines = detect_horizontal_lines_projection(image)
    
    return sorted(list(set(lines)))

def detect_horizontal_lines_projection(image):
    """
    Detect horizontal lines using horizontal projection method.
    
    Args:
        image: Binary image
        
    Returns:
        lines: List of y-coordinates of horizontal lines
    """
    # Calculate horizontal projection
    horizontal_projection = np.sum(image, axis=1)
    
    # Find peaks in the projection (these correspond to horizontal lines)
    lines = []
    threshold = np.max(horizontal_projection) * 0.3  # 30% of max intensity
    
    for i, projection_value in enumerate(horizontal_projection):
        if projection_value > threshold:
            lines.append(i)
    
    # Group nearby lines and take the average
    if lines:
        grouped_lines = []
        current_group = [lines[0]]
        
        for i in range(1, len(lines)):
            if lines[i] - lines[i-1] < 5:  # Within 5 pixels
                current_group.append(lines[i])
            else:
                # Average the current group and add to result
                grouped_lines.append(int(np.mean(current_group)))
                current_group = [lines[i]]
        
        # Add the last group
        if current_group:
            grouped_lines.append(int(np.mean(current_group)))
        
        return grouped_lines
    
    return []

def detect_vertical_lines(image):
    """
    Detect vertical lines in the table structure.
    
    Args:
        image: Binary image
        
    Returns:
        lines: List of x-coordinates of vertical lines
    """
    # Use morphological operations to detect vertical lines
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    vertical_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, vertical_kernel)
    
    # Find contours of vertical lines
    contours, _ = cv2.findContours(vertical_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    lines = []
    for contour in contours:
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        
        # Check if it's a vertical line (height > width)
        if h > w * 5 and h > 50:  # Reasonable vertical line
            lines.append(x)
    
    return sorted(list(set(lines)))

def extract_cell_content(image, bbox):
    """
    Extract content from a specific cell region.
    
    Args:
        image: Full image
        bbox: Bounding box (x, y, w, h) of the cell
        
    Returns:
        cell_image: Cropped cell image
    """
    if not bbox or len(bbox) != 4:
        return None
    
    try:
        x, y, w, h = bbox
        x, y, w, h = int(x), int(y), int(w), int(h)  # Ensure integers
        
        # Add small padding
        padding = 2
        x_start = max(0, x - padding)
        y_start = max(0, y - padding)
        x_end = min(image.shape[1], x + w + padding)
        y_end = min(image.shape[0], y + h + padding)
        
        # Ensure valid slice indices
        if x_start >= x_end or y_start >= y_end:
            return None
        
        cell_image = image[y_start:y_end, x_start:x_end]
        
        return cell_image
    except Exception as e:
        print(f"Error extracting cell content: {e}")
        return None

def organize_table_cells(regions):
    """
    Organize detected cells into a structured table format.
    
    Args:
        regions: Dictionary containing cell regions
        
    Returns:
        table_data: Structured table data
    """
    table_data = []
    
    # Group cells by row
    num_rows = len(regions['questions'])
    num_cols = 6  # 6 sub-questions per question
    
    for row_idx in range(num_rows):
        row_data = {
            'question_bbox': regions['questions'][row_idx] if row_idx < len(regions['questions']) else None,
            'subquestion_bboxes': [],
            'marks_bboxes': []
        }
        
        # Add sub-question cells for this row
        start_idx = row_idx * num_cols
        for col_idx in range(num_cols):
            cell_idx = start_idx + col_idx
            if cell_idx < len(regions['subquestions']):
                row_data['subquestion_bboxes'].append(regions['subquestions'][cell_idx])
            else:
                row_data['subquestion_bboxes'].append(None)
                
            if cell_idx < len(regions['marks']):
                row_data['marks_bboxes'].append(regions['marks'][cell_idx])
            else:
                row_data['marks_bboxes'].append(None)
        
        table_data.append(row_data)
    
    return table_data
