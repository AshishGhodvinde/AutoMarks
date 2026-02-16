import requests

# Test mobile upload with the sample image
def test_mobile_upload():
    url = "http://localhost:8000/mobile_upload"
    
    # Prepare the file
    with open("test_marksheet.png", "rb") as f:
        files = {"image": f}
        data = {"student_id": "TEST001"}
        
        try:
            response = requests.post(url, files=files, data=data)
            print(f"Status Code: {response.status_code}")
            print(f"Response: {response.json()}")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    test_mobile_upload()
