import os
from dotenv import load_dotenv

# Load environment variables at the very top
load_dotenv()

import google.generativeai as genai
from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from pydantic import BaseModel
import json
import PyPDF2
import io
from fastapi.middleware.cors import CORSMiddleware

# --- CONFIGURATION ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables")

genai.configure(api_key=GEMINI_API_KEY)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- DATA MODELS ---
class GapAnalysisRequest(BaseModel):
    user_profile: str
    target_role: str
    user_id: str  # Required now

# --- ROUTES ---
@app.get("/")
def read_root():
    return {"message": "Welcome to GapMap Backend"}

@app.post("/analyze_gap")
async def analyze_gap(
    target_role: str = Form(...),
    user_profile: str = Form(None),
    user_id: str = Form(...),
    resume_file: UploadFile = File(None)
):
    print(f"Received request for role: {target_role}") 
    print(f"Processing request for User ID: {user_id}")
    
    # --- PDF EXTRACTION LOGIC ---
    full_profile = user_profile or ""
    
    if resume_file:
        print(f"Processing uploaded file: {resume_file.filename}")
        try:
            content = await resume_file.read()
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))
            pdf_text = ""
            for page in pdf_reader.pages:
                pdf_text += page.extract_text() + "\n"
            
            full_profile += f"\n\n[RESUME CONTENT]:\n{pdf_text}"
            print("PDF extracted successfully.")
        except Exception as file_err:
            print(f"FILE READ ERROR: {file_err}")
            # Don't fail the whole request, just log it
            full_profile += f"\n[Error reading resume file: {str(file_err)}]"

    try:
        # UPDATED: Using 'gemini-flash-latest' which has a generous FREE tier
        model = genai.GenerativeModel('gemini-flash-latest')
        
        prompt = f"""
        Act as a strict Career Coach.
        Compare this Candidate Profile against the Target Role.
        
        Target Role: {target_role}
        Candidate Profile: {full_profile}
        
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
        analysis_result = json.loads(clean_text)

        # --- DB LOGGING (Supabase REST API) ---
        if SUPABASE_URL and SUPABASE_KEY:
            try:
                import httpx
                # Ensure URL ends with /rest/v1/
                db_url = f"{SUPABASE_URL.rstrip('/')}/rest/v1/gap_analyses"
                headers = {
                    "apikey": SUPABASE_KEY,
                    "Authorization": f"Bearer {SUPABASE_KEY}",
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal"
                }
                payload = {
                    "target_role": target_role,
                    "user_profile": full_profile,
                    "match_score": analysis_result.get("match_score"),
                    "missing_skills": analysis_result.get("missing_skills"), # Supabase stores JSONB automatically
                    "ai_advice": analysis_result.get("study_plan"),
                    "user_id": user_id
                }
                
                # Verify payload is JSON serializable (pydantic/httpx handles it)
                # Fire and forget (ish) - we await it but catch errors
                async with httpx.AsyncClient() as client:
                    await client.post(db_url, json=payload, headers=headers)
                    print("Log inserted into Supabase successfully.")
                    
            except Exception as db_err:
                print(f"DB LOGGING ERROR: {db_err}")
                # We do NOT fail the request if DB logging fails
        
        return analysis_result

    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}")
        return {
            "match_score": 0,
            "missing_skills": [f"Error: {str(e)}"],
            "study_plan": "Please check the terminal for the error detail."
        }

# --- NEW: Adaptive Verification Endpoint ---
class QuizRequest(BaseModel):
    skill_name: str
    level: str

@app.post("/generate_quiz")
async def generate_quiz(request: QuizRequest):
    print(f"Generating {request.level} quiz for: {request.skill_name}")
    try:
        model = genai.GenerativeModel('gemini-flash-latest')
        
        prompt = f"""
        Act as a strict technical interviewer.
        Generate exactly 5 multiple-choice questions to test a {request.level} level understanding of {request.skill_name}.
        
        Return ONLY a valid JSON array (no markdown, no backticks). It MUST follow this exact structure:
        [
          {{
            "question": "Real technical question text here?",
            "options": ["Real Option 1", "Real Option 2", "Real Option 3", "Real Option 4"],
            "correct_answer": "Real Option 1",
            "explanation": "Brief technical explanation of why this is correct."
          }}
        ]
        """
        
        response = model.generate_content(prompt)
        
        # Clean up the response just in case Gemini adds formatting
        clean_text = response.text.replace("```json", "").replace("```", "").strip()
        
        return json.loads(clean_text)

    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}")
        return {"error": str(e)}

# --- NEW: Custom Study Plan Endpoint ---
class StudyPlanRequest(BaseModel):
    skill_name: str
    level: str

@app.post("/generate_study_plan")
async def generate_study_plan(request: StudyPlanRequest):
    print(f"Generating study plan for: {request.skill_name} ({request.level})")
    try:
        model = genai.GenerativeModel('gemini-flash-latest')
        
        prompt = f"""
        A user failed a {request.level} level quiz on {request.skill_name}.
        Act as a technical tutor and create a custom recovery study plan for them.
        
        Return a VALID JSON response (and nothing else) with this EXACT structure:
        {{
            "overview": "Brief encouragement and analysis of why this level is hard.",
            "week1": ["Actionable Step 1", "Actionable Step 2", "Resource to read"],
            "week2": ["Actionable Step 1", "Actionable Step 2", "Mini Exercise"],
            "project_idea": "A specific small project to build to prove mastery."
        }}
        """
        
        response = model.generate_content(prompt)
        
        # Clean up the response
        clean_text = response.text.replace("```json", "").replace("```", "").strip()
        
        return json.loads(clean_text)

    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}")
        return {"error": str(e)}

# --- NEW: Recruiter Talent Search Endpoint ---
class TalentSearchRequest(BaseModel):
    query: str

@app.post("/search_talent")
async def search_talent(request: TalentSearchRequest):
    print(f"Searching for talent with skill: {request.query}")
    try:
        import httpx
        
        # 1. Query Supabase via REST API
        # Ensure URL ends with /rest/v1/
        db_url = f"{SUPABASE_URL.rstrip('/')}/rest/v1/user_skills"
        
        # Query parameters for ilike search
        # syntax: column=ilike.*value*
        params = {
            "skill_name": f"ilike.%{request.query}%",
            "select": "*"
        }
        
        headers = {
            "apikey": SUPABASE_KEY,
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "Content-Type": "application/json"
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.get(db_url, params=params, headers=headers)
            
            if response.status_code != 200:
                print(f"Supabase Error: {response.text}")
                return {"error": f"Database error: {response.status_code}"}
                
            raw_skills = response.json()
        
        candidates = {}

        # 2. Group by User ID
        for skill in raw_skills:
            user_id = skill['user_id']
            if user_id not in candidates:
                candidates[user_id] = []
            
            candidates[user_id].append({
                "skill_name": skill['skill_name'],
                "verified_level": skill['verified_level'],
                "created_at": skill['created_at']
            })
        
        return candidates

    except Exception as e:
        print(f"SEARCH ERROR: {str(e)}")
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

