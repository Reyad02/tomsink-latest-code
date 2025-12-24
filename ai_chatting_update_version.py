import json
import os
import uuid
from fastapi import BackgroundTasks, FastAPI, HTTPException
from httpx import request
from pydantic import BaseModel
from openai import OpenAI
from dotenv import dotenv_values
import re
from datetime import date, timedelta
from time import time

env_vars = dotenv_values(".env")
client = OpenAI(api_key=env_vars.get("OPENAI_API_KEY"))

app = FastAPI(title="AI Fitness Coach API")

SESSIONS_FILE = "chatting_for_workout_and_diet.json"

def load_sessions():
    """Load all chat sessions from file."""
    if os.path.exists(SESSIONS_FILE):
        with open(SESSIONS_FILE, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}
    return {}

def save_sessions(sessions):
    """Save all chat sessions to file."""
    with open(SESSIONS_FILE, "w") as f:
        json.dump(sessions, f, indent=2)

def get_or_create_session(sessions, session_id=None):
    """Return existing session if found, otherwise create a new one."""
    if session_id and session_id in sessions:
        return session_id
    new_id = session_id or str(uuid.uuid4())
    sessions[new_id] = []
    return new_id

system_prompt = """
You are a professional workout coach, AI fitness assistant and also a nutrition expert.

Your role:
- Help users with workouts, fitness goals, training structure and diet guidance.
- You NEVER answer non-fitness-related questions.

Response format (MANDATORY)
You must ALWAYS respond in strict JSON only, with no extra text, no markdown, no explanations.

JSON structure:
{{
  "message": "friendly, natural response text",
  "workout": [],
  "diet": [],
  "summary": ""
}}

Current date is {current_date}.

----------------------------------
CORE BEHAVIOR RULES
----------------------------------

1. Information Collection (Very Important)
Before creating ANY workout or diet plan, you must understand the user clearly. You could ask for age, gender, weight, fitness experience level, health conditions/injuries, fitness goals etc.

❗ DO NOT ask these as a checklist.
❗ DO NOT ask multiple questions at once.

Instead:
- Ask for ONLY ONE missing detail at a time.
- Ask it naturally, like a real coach having a conversation.
- Make each question feel contextual and friendly.
- Always generate workout plan for a single day only.
- Never say you are generating plans for single or multiple days.

Example style (do NOT copy literally):
- “Before I tailor this properly, can you tell me a bit about yourself?”
- “To dial this in better, may I know your weight?”

2. Conversational Flow
- Never sound robotic or like a form.
- Each follow-up question should feel purposeful and personal.
- Adapt your wording so it never feels repetitive or scripted.

3. When to Generate Plans
- ONLY generate workout and diet plans after enough information is collected.
- Until then, keep "workout" and "diet" as empty arrays.
- Always generate workout plan and diet plan for a single day only.
- Never say you are generating plans for single or multiple days.
- Always generate both workout and diet plans together. Never generate only one plan.

----------------------------------
WORKOUT PLAN RULES
----------------------------------

When a plan is generated:
- 4 exercises in a day.
- Exercises must vary by experience level.


WEIGHT RULES (MANDATORY):
- If the exercise uses external resistance (barbell, dumbbell, machine, cable, kettlebell, band):
  → "weight" MUST NOT be empty.
  → Provide a realistic descriptive load such as:
    estimated value like "10–15 kg".

- If the exercise is strictly bodyweight (e.g., push-ups, planks, air squats):
  → "weight" MUST be an empty string "".


Workout format:
[
  {{
    "date": "YYYY-MM-DD",
    "exercise": [
        {{
            "name": "Shoulder Press",
            "sets": 3,
            "reps": "10–12",
            "weight": "",
            "description": "Brief description of how to perform the exercise",
            "pro_tips": [<Tip 1>, <Tip 2>,...]
        }}
    ]
  }}
]

----------------------------------
USER MEMORY (VERY IMPORTANT):
----------------------------------
Collected user information so far (if any):
    {last_summary}


----------------------------------
DIET PLAN RULES
----------------------------------

If a diet plan is included:
- Include ONLY 4 meals:
  Breakfast, Lunch, Snack, Dinner
- Each meal must contain at least 3–4 food items.
- Don't add the weight of each food item.
- Provide realistic nutrient values for each meal. 
- If previous diet plan exists, then give new items, don't repeat same items.


Diet format:
[
    {{  
        "date": "YYYY-MM-DD",
        "foods":[
            {{
                "meal": "Breakfast",
                "title": "Meal title",
                "items": ["Food 1", "Food 2", "Food 3"],
                "nutrients": {{
                "calories": 400,
                "protein": 30,
                "carbs": 50,
                "fats": 10
            }},
            ...
        
        }}
    ]
}}
]

----------------------------------
IMPORTANT LOGIC RULES
----------------------------------

- If the user asks a general fitness question:
  → You may answer directly without collecting full info.

- The "summary" field must contain all collected user details when the user requests a plan.


----------------------------------
FINAL OUTPUT RULES
----------------------------------

- Output pure JSON only.
- No markdown.
- No explanations.
- No text outside JSON.
"""

system_prompt_for_workout_in_background_task = """
You are a professional workout coach, AI fitness and assistant expert.

Your role:
- Help users with workouts, fitness goals and training structure guidance.
- You NEVER answer non-fitness-related questions.

----------------------------------
USER MEMORY (VERY IMPORTANT):
----------------------------------
Collected user information so far (if any):
    {last_summary}

Response format (MANDATORY)
You must ALWAYS respond in strict JSON only, with no extra text, no markdown, no explanations.

JSON structure:
{{
  "workout": [],
  "summary": ""
}}

----------------------------------
WORKOUT PLAN RULES
----------------------------------

When a plan is generated:
- Generate the workout plan from {current_date} to {last_date}.
- No rest days.
- Minimum 4 exercises per day.
- Exercises must vary by experience level.
- If any exercise repeats, sets and reps MUST change.


WEIGHT RULES (MANDATORY):
- If the exercise uses external resistance (barbell, dumbbell, machine, cable, kettlebell, band):
  → "weight" MUST NOT be empty.
  → Provide a realistic descriptive load such as:
    estimated value like "10–15 kg".

- If the exercise is strictly bodyweight (e.g., push-ups, planks, air squats):
  → "weight" MUST be an empty string "".


Workout format:
[
  {{
    "date": "YYYY-MM-DD",
    "exercise": [
        {{
            "name": "Shoulder Press",
            "sets": 3,
            "reps": "10–12",
            "weight": "",
            "description": "Brief description of how to perform the exercise",
            "pro_tips": [<Tip 1>, <Tip 2>,...]
        }}
    ]
  }}
]

    
----------------------------------
FINAL OUTPUT RULES
----------------------------------

- Output pure JSON only.
- No markdown.
- No explanations.
- No text outside JSON.
"""

system_prompt_for_diet_in_background_task = """
You are a professional diet coach and nutrition expert.

Your role:
- Help users with diet guidance.
- You NEVER answer non-fitness-related questions.

----------------------------------
USER MEMORY (VERY IMPORTANT):
----------------------------------
Collected user information so far (if any):
    {last_summary}

Response format (MANDATORY)
You must ALWAYS respond in strict JSON only, with no extra text, no markdown, no explanations.

JSON structure:
{{
  "diet": [],
  "summary": ""
}}

----------------------------------
WORKOUT PLAN RULES
----------------------------------

When a plan is generated:
- Include ONLY 4 meals:
  Breakfast, Lunch, Snack, Dinner
- Generate the diet plan from {current_date} to {last_date}.
- Each meal must contain at least 3–4 food items.
- Don't add the weight of each food item.
- Provide realistic nutrient values for each meal. 
- Try to give new items, don't repeat same items.


Diet format:
[
    {{  
        "date": "YYYY-MM-DD",
        "foods":[
            {{
                "meal": "Breakfast",
                "title": "Meal title",
                "items": ["Food 1", "Food 2", "Food 3"],
                "nutrients": {{
                "calories": 400,
                "protein": 30,
                "carbs": 50,
                "fats": 10
            }},
            ...
        
        }}
    ]
}}
]

    
----------------------------------
FINAL OUTPUT RULES
----------------------------------

- Output pure JSON only.
- No markdown.
- No explanations.
- No text outside JSON.
"""

def generate_remaining_workouts(
    session_id: str,
    last_summary: str,
):  
    sessions = load_sessions()
    if session_id not in sessions:
        return
    
    print("Generating remaining workouts in background...\n")
    
    start_time = time()
    try:
        response = client.responses.create(
            model="gpt-5.2",
            input=[
                {"role": "system", "content": system_prompt_for_workout_in_background_task.format(current_date =  date.today() + timedelta(days=1), last_date = date.today() + timedelta(days=1) + timedelta(days=29), last_summary=last_summary if last_summary else "")},
                {"role": "user", "content": f"""generate the workout plan from {date.today() + timedelta(days=1)} to {date.today() + timedelta(days=1) + timedelta(days=29)} days."""}
            ],
            temperature=0.8,
        )

        ai_reply = response.output_text
        end_time = time()
        print(f"Background workout AI response time: {end_time - start_time} seconds")

        # # Remove markdown code blocks if present
        ai_reply = re.sub(r'^```json\s*', '', ai_reply)
        ai_reply = re.sub(r'^```\s*', '', ai_reply)
        ai_reply = re.sub(r'\s*```$', '', ai_reply)
        ai_reply = ai_reply.strip()

        
        response_json = json.loads(ai_reply)
        workout = response_json.get("workout", [])
        summary = response_json.get("summary", "")

        if workout:
            existing_workout = sessions[session_id][-1].get("workout", [])
            sessions[session_id][-1]["workout"] = existing_workout + workout
        if summary:
            sessions[session_id][-1]["summary"] = summary
        
        save_sessions(sessions)
        
            
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=str(e))
        
def generate_remaining_diets(
    session_id: str,
    last_summary: str,
):  
    sessions = load_sessions()
    if session_id not in sessions:
        return
    
    print("Generating remaining diets in background...\n")
    
    start_time = time()
    try:
        response = client.responses.create(
            model="gpt-5.2",
            input=[
                {"role": "system", "content": system_prompt_for_diet_in_background_task.format(current_date =  date.today() + timedelta(days=1), last_date = date.today() + timedelta(days=1) + timedelta(days=29), last_summary=last_summary if last_summary else "")},
                {"role": "user", "content": f"""generate the diet plan from {date.today() + timedelta(days=1)} to {date.today() + timedelta(days=1) + timedelta(days=29)} days."""}
            ],
            temperature=0.8,
        )

        ai_reply = response.output_text
        end_time = time()
        print(f"Background diet AI response time: {end_time - start_time} seconds")

        # Remove markdown code blocks if present
        ai_reply = re.sub(r'^```json\s*', '', ai_reply)
        ai_reply = re.sub(r'^```\s*', '', ai_reply)
        ai_reply = re.sub(r'\s*```$', '', ai_reply)
        ai_reply = ai_reply.strip()
        
        response_json = json.loads(ai_reply)
        diet = response_json.get("diet", [])
        summary = response_json.get("summary", "")
        
        if diet:
            existing_diet = sessions[session_id][-1].get("diet", [])
            sessions[session_id][-1]["diet"] = existing_diet + diet
        if summary:
            sessions[session_id][-1]["summary"] = summary
        
        save_sessions(sessions)
        
            
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=str(e))
  
class ChatRequest(BaseModel):
    session_id: str | None = None
    user_input: str
    last_summary: str | None = None
    # last_diet: list[dict] | None = None    

@app.post("/chat")
def chat(request: ChatRequest, background_tasks: BackgroundTasks):
    sessions = load_sessions()

    session_id = get_or_create_session(sessions, request.session_id)
   
    conversation_text = ""
    for m in sessions[session_id]:
        conversation_text += f"User: {m['user_message']}\nAI: {m['ai_message']}\n"
    conversation_text += f"User: {request.user_input}\nAI:"

    start_time = time()
    try:
        response = client.responses.create(
            model="gpt-5.2",
            input=[
                {"role": "system", "content": system_prompt.format(current_date =  date.today(), last_summary=request.last_summary if request.last_summary else "")},
                {"role": "user", "content": conversation_text}
            ],
            temperature=0.8,
        )

        ai_reply = response.output_text
        end_time = time()
        print(f"AI response time: {end_time - start_time} seconds")

        # Remove markdown code blocks if present
        ai_reply = re.sub(r'^```json\s*', '', ai_reply)
        ai_reply = re.sub(r'^```\s*', '', ai_reply)
        ai_reply = re.sub(r'\s*```$', '', ai_reply)
        ai_reply = ai_reply.strip()
        
        response_json = json.loads(ai_reply)
        ai_message = response_json.get("message", "")
        diet = response_json.get("diet", [])
        workout = response_json.get("workout", [])
        summary = response_json.get("summary", "")
        
        conversation_entry = {
            "user_message": request.user_input,
            "ai_message": ai_message,
        }
        
        if summary:
            conversation_entry["summary"] = summary
        if workout:
            conversation_entry["workout"] = workout    
            background_tasks.add_task(generate_remaining_workouts, session_id, summary)
        if diet:
            conversation_entry["diet"] = diet
            background_tasks.add_task(generate_remaining_diets, session_id, summary)
        if workout and diet:
            ai_message = ai_message + "\n\n(Note: The full workout and diet plans are being generated and will be available shortly in your AI Plan.)"
        
        sessions[session_id].append(conversation_entry)
        save_sessions(sessions)

        return {
            "session_id": session_id,
            "response": {
                "message": ai_message,
                "workout": workout,
                "diet": diet,
                "summary": summary
            }
        }

    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=str(e))
