import google.generativeai as genai

# My API Key
genai.configure(api_key="AIzaSyCSKnFiUKfcwhWJZZNGnJ7fOeZzv2xBowU")

print("--- STARTING MODEL CHECK ---")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"AVAILABLE: {m.name}")
except Exception as e:
    print(f"ERROR: {e}")
print("--- END MODEL CHECK ---")
