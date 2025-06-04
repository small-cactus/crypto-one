#!/usr/bin/env python3
"""Check the structure of database tables."""

import os
import psycopg2
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Connect to database
db_url = os.getenv('DB_URL')
conn = psycopg2.connect(db_url)
cur = conn.cursor()

# Get all tables
print("Available tables:")
cur.execute("""
    SELECT table_name 
    FROM information_schema.tables 
    WHERE table_schema = 'public' 
    ORDER BY table_name
""")
for row in cur.fetchall():
    print(f"  - {row[0]}")

# Check if matched_trades exists
cur.execute("""
    SELECT EXISTS (
        SELECT 1 
        FROM information_schema.tables 
        WHERE table_name = 'matched_trades'
    )
""")
exists = cur.fetchone()[0]

if exists:
    # Get column names from matched_trades
    print("\nColumns in matched_trades table:")
    cur.execute("""
        SELECT column_name, data_type, is_nullable
        FROM information_schema.columns 
        WHERE table_name = 'matched_trades'
        ORDER BY ordinal_position
    """)
    for col in cur.fetchall():
        print(f"  {col[0]}: {col[1]} (nullable: {col[2]})")
else:
    print("\nmatched_trades table does not exist!")
    
    # Check for similar tables
    print("\nLooking for similar tables...")
    cur.execute("""
        SELECT table_name 
        FROM information_schema.tables 
        WHERE table_schema = 'public' 
        AND (table_name LIKE '%trade%' OR table_name LIKE '%match%')
        ORDER BY table_name
    """)
    similar = cur.fetchall()
    if similar:
        print("Found these potentially related tables:")
        for row in similar:
            print(f"  - {row[0]}")

conn.close() 