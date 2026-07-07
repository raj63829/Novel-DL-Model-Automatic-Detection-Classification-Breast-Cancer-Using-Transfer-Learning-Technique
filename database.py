import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "db_breast_cancer.db")

def init_db():
    """
    Initialize the SQLite database and create the tables if they don't exist.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create patients table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS patients (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id TEXT NOT NULL,
        name TEXT NOT NULL,
        age INTEGER NOT NULL,
        gender TEXT NOT NULL,
        prediction TEXT NOT NULL,
        confidence REAL NOT NULL,
        doctor_remarks TEXT,
        date_created TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    # Create model_metrics table to store performance metrics of trained models
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS model_metrics (
        model_name TEXT PRIMARY KEY,
        accuracy REAL,
        precision REAL,
        recall REAL,
        f1_score REAL,
        confusion_matrix TEXT,
        date_trained TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    # Insert default mock metrics if not present, so the user sees some comparisons initially
    cursor.execute("SELECT COUNT(*) FROM model_metrics")
    if cursor.fetchone()[0] == 0:
        # Default VGG16 metrics
        cursor.execute("""
        INSERT INTO model_metrics (model_name, accuracy, precision, recall, f1_score, confusion_matrix)
        VALUES ('VGG16 Transfer Learning', 0.942, 0.951, 0.938, 0.944, '[[12, 1], [1, 16]]')
        """)
        # Default Custom CNN metrics
        cursor.execute("""
        INSERT INTO model_metrics (model_name, accuracy, precision, recall, f1_score, confusion_matrix)
        VALUES ('Custom CNN', 0.867, 0.882, 0.857, 0.869, '[[10, 3], [2, 15]]')
        """)
        # Default Random Forest metrics
        cursor.execute("""
        INSERT INTO model_metrics (model_name, accuracy, precision, recall, f1_score, confusion_matrix)
        VALUES ('Random Forest (Baseline)', 0.800, 0.812, 0.800, 0.806, '[[9, 4], [3, 14]]')
        """)
        
    conn.commit()
    conn.close()

def save_patient_record(patient_id, name, age, gender, prediction, confidence, remarks):
    """
    Save a new patient detection record to the database.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO patients (patient_id, name, age, gender, prediction, confidence, doctor_remarks)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (patient_id, name, age, gender, prediction, confidence, remarks))
    conn.commit()
    conn.close()

def get_all_patient_records():
    """
    Retrieve all patient detection records.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, patient_id, name, age, gender, prediction, confidence, doctor_remarks, date_created FROM patients ORDER BY date_created DESC")
    records = cursor.fetchall()
    conn.close()
    return records

def save_model_metrics(model_name, accuracy, precision, recall, f1, cm_string):
    """
    Save or update model performance metrics.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
    INSERT OR REPLACE INTO model_metrics (model_name, accuracy, precision, recall, f1_score, confusion_matrix, date_trained)
    VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
    """, (model_name, accuracy, precision, recall, f1, cm_string))
    conn.commit()
    conn.close()

def get_all_model_metrics():
    """
    Retrieve metrics for all trained models.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT model_name, accuracy, precision, recall, f1_score, confusion_matrix, date_trained FROM model_metrics")
    metrics = cursor.fetchall()
    conn.close()
    return metrics
