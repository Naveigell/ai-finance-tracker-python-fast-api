import datetime
import sqlite3
import uuid
from typing import List, Dict, Optional
import os

from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv('DB_PATH', os.path.join("data", "finance_tracker.db"))


def get_db_connection():
    """Create a database connection to SQLite database."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize the database with the mobile_data table."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS mobile_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uuid TEXT UNIQUE NOT NULL,
            text TEXT NOT NULL,
            prediction TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    conn.commit()
    conn.close()


def insert_mobile_data(
    text: str,
    prediction: str,
    input_uuid=None,
    created_at=None,
) -> str:
    """
    Insert mobile input data into the database.
    
    Args:
        text: Original text input
        prediction: Model prediction
        input_uuid: Optional UUID for the record
        created_at: Optional timestamp for the record
    
    Returns:
        uuid: The unique identifier for the inserted record
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT INTO mobile_data (uuid, text, prediction, created_at)
        VALUES (?, ?, ?, ?)
    """, (
        input_uuid,
        text,
        prediction,
        created_at
    ))
    
    conn.commit()
    conn.close()
    
    return input_uuid


def insert_mobile_data_bulk(data: List[Dict[str, str]]) -> List[str]:
    """
    Insert multiple mobile input data records into the database.
    
    Args:
        data: List of dictionaries with 'text' and 'prediction' keys
    
    Returns:
        List of uuids for the inserted records
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    uuids = []
    for item in data:
        unique_uuid = item["uuid"]
        created_at  = item["created_at"]
        cursor.execute("""
            INSERT INTO mobile_data (uuid, text, prediction, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            unique_uuid,
            item["text"],
            item["prediction"],
            created_at
        ))
        uuids.append(unique_uuid)
    
    conn.commit()
    conn.close()
    
    return uuids


def get_all_mobile_data() -> List[Dict]:
    """
    Retrieve all mobile data from the database for retraining.
    
    Returns:
        List of dictionaries containing all mobile data records
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT * FROM mobile_data ORDER BY created_at DESC")
    rows = cursor.fetchall()
    
    conn.close()
    
    result = []
    for row in rows:
        result.append({
            "id": row["id"],
            "uuid": row["uuid"],
            "text": row["text"],
            "prediction": row["prediction"],
            "created_at": row["created_at"]
        })
    
    return result


def get_mobile_data_by_uuid(uuid: str) -> Optional[Dict]:
    """
    Retrieve a specific mobile data record by UUID.
    
    Args:
        uuid: The unique identifier of the record
    
    Returns:
        Dictionary containing the mobile data record or None if not found
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT * FROM mobile_data WHERE uuid = ?", (uuid,))
    row = cursor.fetchone()
    
    conn.close()
    
    if not row:
        return None
    
    return {
        "id": row["id"],
        "uuid": row["uuid"],
        "text": row["text"],
        "prediction": row["prediction"],
        "created_at": row["created_at"]
    }


def delete_mobile_data(uuid: str) -> bool:
    """
    Delete a mobile data record by UUID.
    
    Args:
        uuid: The unique identifier of the record to delete
    
    Returns:
        True if deleted, False if not found
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("DELETE FROM mobile_data WHERE uuid = ?", (uuid,))
    deleted = cursor.rowcount > 0
    
    conn.commit()
    conn.close()
    
    return deleted


# Initialize database on import
init_db()
