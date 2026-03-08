import cv2
import numpy as np
import os
from PIL import Image
import pickle
import datetime
import csv
import pandas as pd

# Initialize face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Directories
base_dir = os.path.dirname(os.path.abspath(__file__))
image_dir = os.path.join(base_dir, "dataset")
attendance_dir = os.path.join(base_dir, "attendance_records")

# Create directories if they don't exist
if not os.path.exists(image_dir):
    os.makedirs(image_dir)
if not os.path.exists(attendance_dir):
    os.makedirs(attendance_dir)

# Student database (you can expand this)
students_db = {
    1: {"name": "John Doe", "roll_no": "CS001", "department": "Computer Science"},
    2: {"name": "Jane Smith", "roll_no": "CS002", "department": "Computer Science"},
    3: {"name": "Bob Johnson", "roll_no": "EC001", "department": "Electronics"},
    # Add more students as needed
}

def register_student():
    """Register a new student"""
    print("\n=== STUDENT REGISTRATION ===")
    
    # Get student details
    name = input("Enter student name: ")
    roll_no = input("Enter roll number: ")
    department = input("Enter department: ")
    
    # Generate ID (you can use roll number or auto-increment)
    student_id = len(students_db) + 1
    students_db[student_id] = {
        "name": name,
        "roll_no": roll_no,
        "department": department
    }
    
    print(f"\nStudent registered with ID: {student_id}")
    
    # Collect face samples
    print("\n[INFO] Collecting face samples. Look at the camera...")
    
    cam = cv2.VideoCapture(0)
    cam.set(3, 640)
    cam.set(4, 480)
    
    count = 0
    
    while True:
        ret, img = cam.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
            count += 1
            
            # Save face sample
            cv2.imwrite(f"dataset/{roll_no}.{student_id}.{count}.jpg", gray[y:y+h, x:x+w])
            
            # Show progress
            cv2.putText(img, f"Samples: {count}/50", (10, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow('Registration', img)
        
        if cv2.waitKey(1) & 0xFF == ord('q') or count >= 50:
            break
    
    print(f"\n[INFO] {count} samples collected for {name}")
    cam.release()
    cv2.destroyAllWindows()
    
    # Save student database
    with open("students_db.pkl", 'wb') as f:
        pickle.dump(students_db, f)
    
    return student_id

def train_model():
    """Train the recognizer with student faces"""
    print("\n[INFO] Training face recognizer...")
    
    faces = []
    ids = []
    
    for root, dirs, files in os.walk(image_dir):
        for file in files:
            if file.endswith("jpg") or file.endswith("png"):
                path = os.path.join(root, file)
                pil_image = Image.open(path).convert('L')
                image_array = np.array(pil_image, 'uint8')
                
                # Extract ID from filename (roll_no.id.sample.jpg)
                id = int(file.split(".")[1])
                
                faces.append(image_array)
                ids.append(id)
    
    if len(faces) == 0:
        print("[ERROR] No training data found!")
        return False
    
    # Train the recognizer
    recognizer.train(faces, np.array(ids))
    recognizer.save("trainer.yml")
    
    print(f"[INFO] Trained on {len(np.unique(ids))} students")
    return True

def mark_attendance(student_id, confidence):
    """Mark attendance in CSV file"""
    if student_id not in students_db:
        return
    
    student = students_db[student_id]
    
    # Get current date and time
    now = datetime.datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")
    
    # Create attendance filename with current date
    attendance_file = os.path.join(attendance_dir, f"attendance_{date}.csv")
    
    # Check if already marked today
    already_marked = False
    if os.path.exists(attendance_file):
        with open(attendance_file, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) > 0 and row[0] == str(student['roll_no']):
                    already_marked = True
                    break
    
    if not already_marked:
        # Write attendance
        file_exists = os.path.exists(attendance_file)
        with open(attendance_file, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['Roll No', 'Name', 'Department', 'Time', 'Confidence'])
            writer.writerow([student['roll_no'], student['name'], 
                           student['department'], time, f"{confidence:.2f}%"])
        
        print(f"\n✅ Attendance marked for {student['name']} at {time}")
        return True
    else:
        print(f"⚠️ {student['name']} already marked attendance today")
        return False

def take_attendance():
    """Real-time attendance marking"""
    if not os.path.exists("trainer.yml"):
        print("[ERROR] Train the model first!")
        return
    
    # Load trained model
    recognizer.read("trainer.yml")
    
    # Load student database
    global students_db
    if os.path.exists("students_db.pkl"):
        with open("students_db.pkl", 'rb') as f:
            students_db = pickle.load(f)
    
    # Initialize camera
    cam = cv2.VideoCapture(0)
    cam.set(3, 640)
    cam.set(4, 480)
    
    print("\n[INFO] Attendance System Started")
    print("[INFO] Press 'q' to quit")
    print("[INFO] Press 'm' to manually mark attendance")
    print("[INFO] Looking for faces...\n")
    
    # Track marked students in this session
    marked_in_session = set()
    
    while True:
        ret, img = cam.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)
        
        for (x, y, w, h) in faces:
            # Predict face
            id, confidence = recognizer.predict(gray[y:y+h, x:x+w])
            
            # Draw rectangle
            if confidence < 80:  # Recognized face
                color = (0, 255, 0)  # Green
                if id in students_db:
                    student = students_db[id]
                    name = student['name']
                    roll = student['roll_no']
                    
                    # Mark attendance if not already marked in this session
                    if id not in marked_in_session:
                        if mark_attendance(id, 100 - confidence):
                            marked_in_session.add(id)
                else:
                    name = "Unknown"
                    roll = ""
            else:  # Unknown face
                color = (0, 0, 255)  # Red
                name = "Unknown"
                roll = ""
            
            # Display info
            cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
            cv2.putText(img, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.8, color, 2)
            if roll:
                cv2.putText(img, roll, (x, y+h+25), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.6, color, 2)
        
        # Display info on screen
        cv2.putText(img, f"Marked: {len(marked_in_session)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(img, datetime.datetime.now().strftime("%H:%M:%S"), 
                   (500, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Attendance System', img)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            # Manual attendance
            roll = input("Enter roll number to mark manually: ")
            for sid, student in students_db.items():
                if student['roll_no'] == roll:
                    mark_attendance(sid, 100)
                    marked_in_session.add(sid)
                    break
    
    cam.release()
    cv2.destroyAllWindows()
    
    # Generate summary
    generate_daily_summary()

def generate_daily_summary():
    """Generate attendance summary for today"""
    date = datetime.datetime.now().strftime("%Y-%m-%d")
    attendance_file = os.path.join(attendance_dir, f"attendance_{date}.csv")
    
    if os.path.exists(attendance_file):
        df = pd.read_csv(attendance_file)
        print("\n" + "="*50)
        print(f"📊 ATTENDANCE SUMMARY FOR {date}")
        print("="*50)
        print(f"Total Present: {len(df)}")
        print("\nDetails:")
        print(df.to_string(index=False))
        print("="*50)
        
        # Save summary
        summary_file = os.path.join(attendance_dir, f"summary_{date}.txt")
        with open(summary_file, 'w') as f:
            f.write(f"Attendance Summary for {date}\n")
            f.write(f"Total Present: {len(df)}\n\n")
            f.write(df.to_string(index=False))
        print(f"\n✅ Summary saved to: {summary_file}")
    else:
        print("\n📊 No attendance marked today")

def view_attendance():
    """View attendance records"""
    print("\n=== VIEW ATTENDANCE ===")
    print("1. View today's attendance")
    print("2. View attendance by date")
    print("3. View student history")
    
    choice = input("Enter choice (1-3): ")
    
    if choice == '1':
        date = datetime.datetime.now().strftime("%Y-%m-%d")
        file = os.path.join(attendance_dir, f"attendance_{date}.csv")
        if os.path.exists(file):
            df = pd.read_csv(file)
            print(f"\n📊 Attendance for {date}:")
            print(df.to_string(index=False))
        else:
            print("No attendance record for today")
    
    elif choice == '2':
        date = input("Enter date (YYYY-MM-DD): ")
        file = os.path.join(attendance_dir, f"attendance_{date}.csv")
        if os.path.exists(file):
            df = pd.read_csv(file)
            print(f"\n📊 Attendance for {date}:")
            print(df.to_string(index=False))
        else:
            print("No attendance record for this date")
    
    elif choice == '3':
        roll = input("Enter roll number: ")
        all_records = []
        for file in os.listdir(attendance_dir):
            if file.startswith("attendance_") and file.endswith(".csv"):
                df = pd.read_csv(os.path.join(attendance_dir, file))
                student_record = df[df['Roll No'] == roll]
                if not student_record.empty:
                    date = file.replace("attendance_", "").replace(".csv", "")
                    student_record['Date'] = date
                    all_records.append(student_record)
        
        if all_records:
            history = pd.concat(all_records, ignore_index=True)
            print(f"\n📊 Attendance history for Roll No {roll}:")
            print(history[['Date', 'Time', 'Confidence']].to_string(index=False))
            print(f"\nTotal days present: {len(history)}")
        else:
            print("No attendance records found")

def main():
    """Main menu"""
    # Load existing student database if available
    global students_db
    if os.path.exists("students_db.pkl"):
        with open("students_db.pkl", 'rb') as f:
            students_db = pickle.load(f)
    
    while True:
        print("\n" + "="*50)
        print("     FACE RECOGNITION ATTENDANCE SYSTEM")
        print("="*50)
        print("1. 👤 Register New Student")
        print("2. 📸 Train Model")
        print("3. ✅ Take Attendance")
        print("4. 📊 View Attendance Records")
        print("5. 👥 View Registered Students")
        print("6. ❌ Exit")
        print("="*50)
        
        choice = input("Enter your choice (1-6): ")
        
        if choice == '1':
            register_student()
        
        elif choice == '2':
            if len(os.listdir(image_dir)) > 0:
                train_model()
            else:
                print("No student data found. Register students first.")
        
        elif choice == '3':
            if os.path.exists("trainer.yml"):
                take_attendance()
            else:
                print("Train the model first!")
        
        elif choice == '4':
            view_attendance()
        
        elif choice == '5':
            print("\n=== REGISTERED STUDENTS ===")
            for id, student in students_db.items():
                print(f"ID: {id} | {student['name']} | {student['roll_no']} | {student['department']}")
        
        elif choice == '6':
            print("\nThank you for using Attendance System!")
            break
        
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()