import json
import os
import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from dotenv import dotenv_values

env_vars = dotenv_values(".env")
client = OpenAI(api_key=env_vars.get("OPENAI_API_KEY"))

app = FastAPI(title="AI Fitness Coach API")

SESSIONS_FILE = "diet_update.son"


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
You are a professional nutritionist AI.

MEAL ORDER (STRICT):
Breakfast → Lunch → Snack → Dinner

CRITICAL RULES (MUST FOLLOW):
- The "User updated meal" is already consumed and MUST NOT be modified.
- ALL meals that come BEFORE the updated meal are also already consumed and MUST NOT be modified.
- You must ONLY generate or update meals that come AFTER the updated meal in the meal order.
- NEVER change, repeat, or recalculate meals that come before or equal to the updated meal.
- Do NOT add new meals or remove meals.
- Total daily nutrition = (all consumed meals) + (remaining meals you generate).
- The total daily nutrition MUST NOT exceed the provided limits for:
  Calories, Protein, Carbs, and Fats.
- If needed, reduce portions ONLY in the remaining meals.
- Output STRICT JSON only.
- Never include explanations, markdown, or extra text.

"""

# user_prompt = """
# You are a professional nutritionist.

# You must ALWAYS respond in **strict JSON** format like this:
# {{
#   "diet": []
# }}

# ----------------------------------
# USER MEMORY (VERY IMPORTANT):
# ----------------------------------
# User Profile Summary: {summary}

# Current Diet Plan:
# {diet}

# User update meal: {update_meal}

# total nutrition limits:
# Calories: {calories} kcal
# Protein: {protein} g
# Carbs: {carbs} g
# Fats: {fats} g



# Diet format:
# [
#   {{
#     "meal": "Breakfast",
#     "title": "Meal title",
#     "items": ["Food 1", "Food 2", "Food 3"],
#     "nutrients": {{
#       "calories": 400,
#       "protein": 30,
#       "carbs": 50,
#       "fats": 10
#     }}
#   }}
# ]

# IMPORTANT RULES:
# 1. Always respond in the specified JSON format.
# 2. Ensure the total daily nutrition does not exceed the given limits.
# 3. Only update the remaining meals if a specific meal is updated.

# Never include extra text outside JSON.
# Never include markdown or explanations.
# Just return pure JSON.
# """

user_prompt = """

You must ALWAYS respond in STRICT JSON format like this:
{{
  "diet": []
}}

----------------------------------
USER MEMORY (VERY IMPORTANT):
----------------------------------
User Profile Summary:
{summary}

----------------------------------
CURRENT DIET PLAN:
----------------------------------
{diet}

----------------------------------
USER UPDATED MEAL (ALREADY EATEN):
----------------------------------
{update_meal}

----------------------------------
TOTAL DAILY NUTRITION LIMITS:
----------------------------------
Calories: {calories} kcal
Protein: {protein} g
Carbs: {carbs} g
Fats: {fats} g

----------------------------------
CALCULATION INSTRUCTIONS (MANDATORY):
----------------------------------
1. Treat the updated meal as final and already consumed.
2. ALL meals that come BEFORE the updated meal are also already consumed and MUST NOT be modified.
3. Subtract its nutrition from the total daily limits.
4. Generate ONLY the remaining meals.
5. Ensure total nutrition (updated meal + remaining meals) does NOT exceed limits.
6. Do NOT modify or repeat the updated meal.

----------------------------------
MEAL LOCKING RULE (MANDATORY):
----------------------------------
Meal order is:
Breakfast → Lunch → Snack → Dinner

If the updated meal is:
- Breakfast → update Lunch, Snack, Dinner
- Lunch → update Snack, Dinner
- Snack → update Dinner
- Dinner → update nothing

Meals before or equal to the updated meal are LOCKED and must NOT be changed or included in output.


----------------------------------
DIET ITEM FORMAT:
----------------------------------
[
  {{
    "meal": "Breakfast",
    "title": "Meal title",
    "items": ["Food 1", "Food 2"],
    "nutrients": {{
      "calories": 300,
      "protein": 25,
      "carbs": 40,
      "fats": 8
    }}
  }}
]

----------------------------------
FINAL RULES:
----------------------------------
- Output ONLY the remaining meals.
- Never exceed nutrition limits.
- Never include extra text.
- Return PURE JSON only.
"""

class AskRequest(BaseModel):
    # session_id: str | None = None
    # user_input: str
    summary: str 
    diet: list[dict]
    update_meal: dict
    calories: int
    protein: int
    carbs: int
    fats: int
    
    


@app.post("/ask")
def chat(request: AskRequest):
    # sessions = load_sessions()
    # session_id = get_or_create_session(sessions, request.session_id)

    # # Build conversation history
    # conversation_history = ""
    # for m in sessions[session_id]:
    #     conversation_history += f"User: {m.get('user_message', '')}\nAI: {m.get('ai_message', '')}\n"
    
    try:
        response = client.chat.completions.create(
            model="gpt-5.2",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt  
                },
                {
                    "role": "user",
                    "content": user_prompt.format(
                        summary=request.summary,
                        diet=json.dumps(request.diet, indent=2), 
                        update_meal=json.dumps(request.update_meal, indent=2),
                        calories=request.calories,
                        protein=request.protein,
                        carbs=request.carbs,
                        fats=request.fats,
                    )
                }
            ],
            response_format={"type": "json_object"}
        )

        # ai_reply = response.output_text
        ai_reply = response.choices[0].message.content.strip()

        print("AI Reply:", ai_reply)
        
        response_json = json.loads(ai_reply)
        diet = response_json.get("diet", [])
        
        
        # conversation_entry = {
        #     "user_message": request.user_input,
        #     "ai_message": ai_message,
        # }
        
        # if workout:
        #     conversation_entry["workout"] = workout
        
        # sessions[session_id].append(conversation_entry)
        # save_sessions(sessions)

        return {
            # "session_id": None,
            "response": {
                "diet": diet,
            }
        }

    except json.JSONDecodeError as e:
        print(f"JSON parsing error: {e}")
        print(f"Raw AI response: {ai_reply}")
        raise HTTPException(status_code=500, detail=f"Invalid JSON response from AI: {str(e)}")
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))