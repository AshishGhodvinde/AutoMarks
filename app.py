from flask import Flask, render_template, request, jsonify
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename
import tempfile
import threading
import time
from datetime import datetime
import uuid
import gc

# Import utility modules
from utils.image_processing import preprocess_image, resize_image
from utils.table_detection import extract_fixed_layout_cells, organize_table_cells, extract_cell_content
from utils.ocr_utils import extract_question_number
from utils.digit_utils import DigitExtractor, calculate_total_marks
from utils.excel_writer import ExcelWriter

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# Global variables
digit_extractor = None
excel_writer = None
mobile_queue = []
processing_results = []
queue_lock = threading.Lock()

EXCEL_FILE = "unit_test_marks.xlsx"  # ONE fixed Excel file

def initialize_components():
    """Initialize application components."""
    global digit_extractor, excel_writer

    try:
        digit_extractor = DigitExtractor()
        print("Digit extractor initialized")
    except Exception as e:
        print(f"Warning: Digit extractor not available: {e}")
        digit_extractor = None

    try:
        excel_writer = ExcelWriter(excel_path=f"output/{EXCEL_FILE}")
        print("Excel writer initialized")
    except Exception as e:
        print(f"Error initializing Excel writer: {e}")
        return False

    return True

def process_marksheet_image(image_path, student_id):
    """Process a marksheet image and extract marks."""
    try:
        # Step 1: Preprocess image
        processed_image, gray_image = preprocess_image(image_path)
        processed_image = resize_image(processed_image)

        # Debug images
        debug_dir = "uploads/debug"
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(f"{debug_dir}/processed_{student_id}.png", processed_image)

        # Step 2: Detect table structure
        regions = extract_fixed_layout_cells(processed_image)
        table_data = organize_table_cells(regions)

        if not table_data:
            return {"success": False, "error": "Table structure not detected"}

        all_questions_data = []

        # Step 3: Process each question row
        for row_data in table_data:
            question_cell = extract_cell_content(gray_image, row_data["question_bbox"])
            question = extract_question_number(question_cell)

            marks_cells = [
                extract_cell_content(gray_image, bbox)
                for bbox in row_data["marks_bboxes"]
            ]

            if digit_extractor:
                marks_list = digit_extractor.process_multiple_cells(marks_cells)
            else:
                marks_list = [""] * 6

            question_total, _ = calculate_total_marks(marks_list)

            all_questions_data.append({
                "question": question,
                "marks": marks_list,
                "total": question_total
            })

        # Step 4: Save to Excel
        excel_writer.append_student_marks(student_id, all_questions_data)

        return {
            "success": True,
            "student_id": student_id,
            "questions_processed": len(all_questions_data),
            "question_data": all_questions_data
        }

    except Exception as e:
        print(f"Processing error: {e}")
        return {"success": False, "error": str(e)}

@app.route("/")
def index():
    return render_template("mobile.html")

@app.route("/mobile")
def mobile_interface():
    return render_template("mobile.html")

@app.route("/dashboard")
def dashboard_interface():
    return render_template("dashboard.html")

@app.route("/mobile_upload", methods=["POST"])
def mobile_upload():
    try:
        if "image" not in request.files:
            return jsonify({"success": False, "error": "No file uploaded"})

        file = request.files["image"]
        student_id = request.form.get("student_id", "").strip()

        if not student_id:
            return jsonify({"success": False, "error": "Student ID required"})

        if file.filename == "":
            return jsonify({"success": False, "error": "No file selected"})

        if not file.filename.lower().endswith((".png", ".jpg", ".jpeg")):
            return jsonify({"success": False, "error": "Invalid file type"})

        queue_id = str(uuid.uuid4())
        queue_item = {
            "id": queue_id,
            "student_id": student_id,
            "filename": file.filename,
            "status": "processing",
            "timestamp": datetime.now().strftime("%H:%M:%S")
        }

        with queue_lock:
            mobile_queue.append(queue_item)

        # Read file content to memory before starting background thread
        file_content = file.read()
        filename = secure_filename(file.filename)

        def background_task():
            temp_path = None
            try:
                # Save file content to temp location
                temp_path = os.path.join("uploads", f"temp_{uuid.uuid4()}_{filename}")
                with open(temp_path, "wb") as f:
                    f.write(file_content)

                # Force garbage collection to free memory
                gc.collect()

                start = time.time()
                result = process_marksheet_image(temp_path, student_id)
                duration = f"{time.time() - start:.1f}s"

                with queue_lock:
                    for item in mobile_queue:
                        if item["id"] == queue_id:
                            item["status"] = "processed" if result["success"] else "error"
                            item["processing_time"] = duration
                            item["result"] = result

            except Exception as e:
                with queue_lock:
                    for item in mobile_queue:
                        if item["id"] == queue_id:
                            item["status"] = "error"
                            item["result"] = {"error": str(e)}
            
            finally:
                # Clean up temp file
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.unlink(temp_path)
                    except:
                        pass
                
                # Force garbage collection again
                gc.collect()

        threading.Thread(target=background_task, daemon=True).start()

        return jsonify({"success": True, "queue_id": queue_id})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/api/mobile_queue")
def get_mobile_queue():
    with queue_lock:
        return jsonify({"queue": mobile_queue})

@app.route("/api/results")
def get_results():
    with queue_lock:
        return jsonify({"results": processing_results[-20:]})

@app.route("/api/statistics")
def get_statistics():
    try:
        stats = excel_writer.get_statistics()
        return jsonify({"success": True, "statistics": stats})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == "__main__":
    os.makedirs("uploads/debug", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    if not initialize_components():
        print("Failed to initialize application")
        exit(1)

    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect(("8.8.8.8", 80))
    local_ip = s.getsockname()[0]
    s.close()

    print(f"AutoMarks running at http://{local_ip}:8000/mobile")

    app.run(host="0.0.0.0", port=8000, debug=True)
