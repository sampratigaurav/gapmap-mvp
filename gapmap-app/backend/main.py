import os
import google.generativeai as genai
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import json
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# --- CONFIGURATION ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Your API Key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables")

genai.configure(api_key=GEMINI_API_KEY)

# --- DATA MODELS ---
class GapAnalysisRequest(BaseModel):
    user_profile: str
    target_role: str

# --- ROUTES ---
@app.get("/")
def read_root():
    return {"message": "Welcome to GapMap Backend"}

@app.post("/analyze_gap")
async def analyze_gap(request: GapAnalysisRequest):
    print(f"Received request for role: {request.target_role}") 
    
    try:
        # UPDATED: Using 'gemini-flash-latest' which has a generous FREE tier
        model = genai.GenerativeModel('gemini-flash-latest')
        
        prompt = f"""
        Act as a strict Career Coach.
        Compare this Candidate Profile against the Target Role.
        
        Target Role: {request.target_role}
        Candidate Profile: {request.user_profile}
        
        Return a VALID JSON response (and nothing else) with this EXACT structure:
        {{
            "match_score": 50,
            "missing_skills": ["skill1", "skill2"],
            "study_plan": "One sentence advice here."
        }}
        """
        
        response = model.generate_content(prompt)
        print(f"Gemini Raw Response: {response.text}")
        
        # Clean up Markdown (removes ```json ... ```)
        clean_text = response.text.replace("```json", "").replace("```", "").strip()
        
        return json.loads(clean_text)

    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}")
        return {
            "match_score": 0,
            "missing_skills": [f"Error: {str(e)}"],
            "study_plan": "Please check the terminal for the error detail."
        }

# --- NEW: Adaptive Verification Endpoint ---
class ChallengeRequest(BaseModel):
    skill_name: str

@app.post("/generate_challenge")
async def generate_challenge(request: ChallengeRequest):
    print(f"Generating challenge for skill: {request.skill_name}")
    try:
        model = genai.GenerativeModel('gemini-1.5-flash')
        
        prompt = f"""
        Generate a difficult multiple-choice question to test a candidate's knowledge of: "{request.skill_name}".
        
        Return a VALID JSON response (and nothing else) with this EXACT structure:
        {{
            "question": "The actual question text?",
            "options": ["Option A", "Option B", "Option C", "Option D"],
            "correct_index": 0  // (0-3 indicating which option is correct)
        }}
        """
        
        response = model.generate_content(prompt)
        print(f"Gemini Quiz Response: {response.text}")
        
        clean_text = response.text.replace("```json", "").replace("```", "").strip()
        return json.loads(clean_text)
        
    except Exception as e:
        print(f"Error generating challenge: {e}")
        # Fallback Mock Question
        return {
            "question": f"What is a key concept of {request.skill_name}?",
            "options": ["Concept A", "Concept B", "Concept C", "Concept D"],
            "correct_index": 0
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)