# AutoMarks - Local ML-Based Unit Test Marks Management Application

A fully working local desktop-style application for teachers to continuously capture or upload photos of Unit Test marksheets for multiple students, process them locally, and maintain ONE consolidated Excel file containing question-wise marks of all students.

## Features

- **Local Only**: Works completely offline, no cloud dependencies
- **Mobile Friendly**: Access from mobile browser or laptop
- **ML-Powered**: Uses CNN for handwritten digit recognition
- **Continuous Processing**: Keep adding students to the same Excel file
- **Real-time Processing**: Instant feedback after each upload

## System Requirements

- Python 3.8+
- Tesseract OCR
- 8GB RAM recommended
- Web browser (Chrome, Firefox, Safari)

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Tesseract OCR

**Windows:**
```bash
# Download and install from: https://github.com/UB-Mannheim/tesseract/wiki
# Add Tesseract to your PATH during installation
```

**macOS:**
```bash
brew install tesseract
```

**Linux:**
```bash
sudo apt-get install tesseract-ocr
```

### 3. Train the CNN Model (Optional but Recommended)

```bash
cd model
python train_model.py
```

This will create a basic model. For best results, train with actual handwritten digit data.

## Usage

### 1. Start the Application

```bash
python app.py
```

The application will start and show you the local IP address. Access it from any device on the same network.

### 2. Access the Web Interface

Open your browser and go to:
- `http://localhost:8000` (from the same machine)
- `http://<your-laptop-ip>:8000` (from other devices)

### 3. Process Marksheets

1. Enter Student ID / Roll Number
2. Upload or capture a marksheet photo
3. Click "Process Marksheet"
4. View the results
5. Repeat for next students

## Project Structure

```
AutoMarks/
├── app.py                    # Main Flask application
├── templates/
│   └── index.html           # Web interface
├── static/
│   └── style.css           # Styling
├── model/
│   ├── cnn_model.py        # CNN model architecture
│   ├── train_model.py      # Model training script
│   └── model.h5            # Trained model (after training)
├── utils/
│   ├── image_processing.py # Image preprocessing
│   ├── table_detection.py  # Table structure detection
│   ├── ocr_utils.py        # OCR for printed text
│   ├── digit_utils.py      # Handwritten digit recognition
│   └── excel_writer.py     # Excel file management
├── uploads/                 # Temporary upload directory
├── output/
│   └── unit_test_marks.xlsx # Consolidated marks file
└── requirements.txt         # Python dependencies
```

## Expected Input Format

The uploaded image should be a printed table with handwritten marks:

```
| Q.1 | a | b | c | d | e | f |
|------|---|---|---|---|---|---|
|      | 02| 01| - | 02| 02| 01|
| Q.2 | a | b | c | d | e | f |
|------|---|---|---|---|---|---|
|      | 05| - |   |   |   |   |
```

## Excel Output Format

The application creates/updates `unit_test_marks.xlsx` with the following structure:

| Student_ID | Question | a  | b  | c  | d  | e  | f  | Total (/20) |
|------------|----------|----|----|----|----|----|----|-------------|
| 101        | Q.1      | 02 | 01 | -  | 02 | 02 | 01 | 8           |
| 101        | Q.2      | 05 | -  |    |    |    |    | 5           |
| 102        | Q.1      | 01 | 02 | 01 | -  | 02 | 01 | 7           |

## API Endpoints

- `GET /` - Main web interface
- `POST /upload` - Process marksheet image
- `GET /api/statistics` - Get overall statistics
- `GET /api/student/<student_id>` - Get student-specific data
- `GET /api/health` - Health check

## Troubleshooting

### Common Issues

1. **Tesseract not found**: Make sure Tesseract OCR is installed and in your PATH
2. **Model not loaded**: Run `python model/train_model.py` to create a basic model
3. **Table not detected**: Ensure the marksheet has clear table structure
4. **Low accuracy**: Train the CNN model with actual handwritten digits

### Debug Mode

The application runs in debug mode by default. Check the console for detailed error messages.

## Performance Tips

- Use good quality images with proper lighting
- Ensure the marksheet is flat and not skewed
- Higher resolution images work better (but keep file size < 16MB)
- Train the CNN model with your specific handwriting style for better accuracy

## Limitations

- Works best with consistent marksheet formats
- Handwriting recognition accuracy depends on training data
- Requires clear table structure in images
- Single user processing (no concurrent uploads)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is open source and available under the MIT License.
