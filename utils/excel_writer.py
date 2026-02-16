import pandas as pd
import os
from datetime import datetime

class ExcelWriter:
    def __init__(self, excel_path='output/unit_test_marks.xlsx'):
        """
        Initialize the Excel writer.
        
        Args:
            excel_path: Path to the Excel file
        """
        self.excel_path = excel_path
        self.columns = ['Student_ID', 'Question', 'a', 'b', 'c', 'd', 'e', 'f', 'Total (/20)']
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(excel_path), exist_ok=True)
    
    def create_excel_file(self):
        """
        Create a new Excel file with headers.
        """
        # Create empty DataFrame with headers
        df = pd.DataFrame(columns=self.columns)
        
        # Save to Excel
        df.to_excel(self.excel_path, index=False, engine='openpyxl')
        print(f"Created new Excel file: {self.excel_path}")
    
    def load_existing_data(self):
        """
        Load existing data from Excel file.
        
        Returns:
            df: Existing DataFrame or None if file doesn't exist
        """
        if os.path.exists(self.excel_path):
            try:
                df = pd.read_excel(self.excel_path, engine='openpyxl')
                print(f"Loaded existing data from {self.excel_path}")
                print(f"Current records: {len(df)}")
                return df
            except Exception as e:
                print(f"Error loading Excel file: {e}")
                return None
        else:
            print("Excel file does not exist. Will create new one.")
            return None
    
    def append_student_marks(self, student_id, question_data):
        """
        Append marks for a single student to the Excel file.
        
        Args:
            student_id: Student ID/Roll number
            question_data: List of dictionaries containing question marks
                          Each dict should have:
                          - 'question': Question number (e.g., "Q.1")
                          - 'marks': List of 6 marks for sub-questions a-f
                          - 'total': Total marks for this question
        """
        # Load existing data or create new DataFrame
        existing_df = self.load_existing_data()
        
        if existing_df is None:
            # Create new Excel file
            self.create_excel_file()
            existing_df = pd.DataFrame(columns=self.columns)
        
        # Prepare new rows for this student
        new_rows = []
        
        for question_info in question_data:
            question = question_info['question']
            marks = question_info['marks']
            total = question_info['total']
            
            # Ensure we have exactly 6 sub-question marks
            while len(marks) < 6:
                marks.append("")  # Empty for missing sub-questions
            
            # Create row data
            row_data = {
                'Student_ID': student_id,
                'Question': question,
                'a': marks[0] if len(marks) > 0 else "",
                'b': marks[1] if len(marks) > 1 else "",
                'c': marks[2] if len(marks) > 2 else "",
                'd': marks[3] if len(marks) > 3 else "",
                'e': marks[4] if len(marks) > 4 else "",
                'f': marks[5] if len(marks) > 5 else "",
                'Total (/20)': total
            }
            
            new_rows.append(row_data)
        
        # Create DataFrame for new rows
        new_df = pd.DataFrame(new_rows)
        
        # Append to existing data
        updated_df = pd.concat([existing_df, new_df], ignore_index=True)
        
        # Save back to Excel
        updated_df.to_excel(self.excel_path, index=False, engine='openpyxl')
        
        print(f"Appended {len(new_rows)} rows for student {student_id}")
        print(f"Total records in Excel: {len(updated_df)}")
        
        return len(new_rows)
    
    def append_single_question(self, student_id, question, marks_list, total):
        """
        Append a single question's marks for a student.
        
        Args:
            student_id: Student ID/Roll number
            question: Question number (e.g., "Q.1")
            marks_list: List of 6 marks for sub-questions a-f
            total: Total marks for this question
        """
        question_data = [{
            'question': question,
            'marks': marks_list,
            'total': total
        }]
        
        return self.append_student_marks(student_id, question_data)
    
    def get_student_summary(self, student_id):
        """
        Get summary of marks for a specific student.
        
        Args:
            student_id: Student ID to search for
            
        Returns:
            summary: Dictionary with student's marks summary
        """
        df = self.load_existing_data()
        
        if df is None:
            return None
        
        # Filter data for this student
        student_data = df[df['Student_ID'] == student_id]
        
        if student_data.empty:
            return None
        
        # Calculate summary
        summary = {
            'student_id': student_id,
            'total_questions': len(student_data),
            'grand_total': student_data['Total (/20)'].sum(),
            'questions': []
        }
        
        for _, row in student_data.iterrows():
            question_info = {
                'question': row['Question'],
                'marks': [row['a'], row['b'], row['c'], row['d'], row['e'], row['f']],
                'total': row['Total (/20)']
            }
            summary['questions'].append(question_info)
        
        return summary
    
    def get_all_students_summary(self):
        """
        Get summary of all students in the Excel file.
        
        Returns:
            all_summary: List of student summaries
        """
        df = self.load_existing_data()
        
        if df is None:
            return []
        
        # Get unique student IDs
        student_ids = df['Student_ID'].unique()
        
        all_summary = []
        for student_id in student_ids:
            summary = self.get_student_summary(student_id)
            if summary:
                all_summary.append(summary)
        
        return all_summary
    
    def validate_excel_structure(self):
        """
        Validate that the Excel file has the correct structure.
        
        Returns:
            is_valid: True if structure is correct
            issues: List of any issues found
        """
        if not os.path.exists(self.excel_path):
            return False, ["Excel file does not exist"]
        
        try:
            df = pd.read_excel(self.excel_path, engine='openpyxl')
            
            issues = []
            
            # Check columns
            expected_columns = set(self.columns)
            actual_columns = set(df.columns)
            
            missing_columns = expected_columns - actual_columns
            extra_columns = actual_columns - expected_columns
            
            if missing_columns:
                issues.append(f"Missing columns: {missing_columns}")
            
            if extra_columns:
                issues.append(f"Extra columns: {extra_columns}")
            
            # Check data types
            if 'Student_ID' in df.columns:
                if df['Student_ID'].isnull().any():
                    issues.append("Some Student_ID values are empty")
            
            if 'Total (/20)' in df.columns:
                # Check if totals are reasonable
                invalid_totals = df[(df['Total (/20)'] < 0) | (df['Total (/20)'] > 20)]
                if not invalid_totals.empty:
                    issues.append(f"Found {len(invalid_totals)} invalid total marks")
            
            return len(issues) == 0, issues
            
        except Exception as e:
            return False, [f"Error reading Excel file: {e}"]
    
    def backup_excel_file(self):
        """
        Create a backup of the Excel file.
        
        Returns:
            backup_path: Path to the backup file
        """
        if not os.path.exists(self.excel_path):
            return None
        
        # Create backup filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = self.excel_path.replace('.xlsx', f'_backup_{timestamp}.xlsx')
        
        try:
            df = pd.read_excel(self.excel_path, engine='openpyxl')
            df.to_excel(backup_path, index=False, engine='openpyxl')
            print(f"Created backup: {backup_path}")
            return backup_path
        except Exception as e:
            print(f"Error creating backup: {e}")
            return None
    
    def get_statistics(self):
        """
        Get statistics from the Excel file.
        
        Returns:
            stats: Dictionary with various statistics
        """
        df = self.load_existing_data()
        
        if df is None:
            return {}
        
        stats = {
            'total_students': df['Student_ID'].nunique(),
            'total_records': len(df),
            'total_questions': df['Question'].nunique(),
            'average_total': df['Total (/20)'].mean(),
            'max_total': df['Total (/20)'].max(),
            'min_total': df['Total (/20)'].min(),
            'students_per_question': {}
        }
        
        # Students per question
        for question in df['Question'].unique():
            question_data = df[df['Question'] == question]
            stats['students_per_question'][question] = len(question_data)
        
        return stats
