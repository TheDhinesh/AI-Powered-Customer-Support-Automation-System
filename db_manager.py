import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.db")

def get_connection():
    return sqlite3.connect(DB_PATH)

def init_db():
    """Initializes the support history database and creates the necessary tables."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS support_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id TEXT NOT NULL,
            query TEXT NOT NULL,
            response TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()
    print(f"[SQLite DB] Initialized database at {DB_PATH}")

def log_support_interaction(customer_id: str, query: str, response: str):
    """Logs a support interaction query and response to the SQLite database."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO support_history (customer_id, query, response)
        VALUES (?, ?, ?)
    """, (customer_id, query, response))
    conn.commit()
    conn.close()
    print(f"[SQLite DB] Logged interaction for customer '{customer_id}': Query='{query[:40]}...', Response='{response[:40]}...'")

def get_last_interaction(customer_id: str):
    """Retrieves the last support interaction for a specific customer."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT query, response, timestamp FROM support_history
        WHERE customer_id = ? AND response IS NOT NULL
        ORDER BY timestamp DESC LIMIT 1
    """, (customer_id,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return dict(row)
    return None

def clear_history():
    """Clears all records from support_history."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM support_history")
    conn.commit()
    conn.close()
    print("[SQLite DB] Cleared support history.")

if __name__ == "__main__":
    init_db()
