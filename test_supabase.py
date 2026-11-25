
from supabase import create_client
from backend.core.config import SUPABASE_URL, SUPABASE_ANON_KEY

try:
    supabase = create_client(
        SUPABASE_URL,
        SUPABASE_ANON_KEY
    )

    response = supabase.table("analyses").select("*").limit(1).execute()

    print("Supabase connection successful!")
    print("Database is accessible.")

except Exception as e:
    print("Supabase connection failed!")
    print("Error:", str(e))
