import io
import os
import pandas as pd
import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from groq import Groq
from dotenv import load_dotenv

# загружаем .env
load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------- МОДЕЛИ --------------------

class Subject(BaseModel):
    name: str
    grades: List[int]

class ChatMessage(BaseModel):
    message: str
    grades_context: Optional[str] = None

# -------------------- GPA ЛОГИКА --------------------

def convert_to_us_gpa(grade: int) -> float:
    mapping = {
        5: 4.0,
        4: 3.0,
        3: 2.0,
        2: 1.0,
        1: 0.0
    }
    return mapping.get(grade, 0.0)

def calculate_analysis(subjects_list: List[Subject]):
    results = []
    total_gpa = 0
    total_us_gpa = 0
    count = 0

    for item in subjects_list:
        valid_grades = [g for g in item.grades if 1 <= g <= 5]

        if not valid_grades or not item.name.strip():
            continue

        avg = sum(valid_grades) / len(valid_grades)

        us_grades = [convert_to_us_gpa(g) for g in valid_grades]
        us_avg = sum(us_grades) / len(us_grades)

        total_gpa += avg
        total_us_gpa += us_avg
        count += 1

        results.append({
            "name": item.name,
            "avg": round(avg, 2),
            "us_gpa": round(us_avg, 2)
        })

    final_gpa = round(total_gpa / count, 2) if count > 0 else 0
    final_us_gpa = round(total_us_gpa / count, 2) if count > 0 else 0

    return {
        "subjects": results,
        "gpa": final_gpa,
        "us_gpa": final_us_gpa,
        "chart_labels": [r["name"] for r in results],
        "chart_values": [r["avg"] for r in results]
    }

# -------------------- API --------------------

@app.post("/analyze")
async def analyze_manual(data: dict):
    subjects = [Subject(**s) for s in data.get("subjects", [])]
    return calculate_analysis(subjects)

@app.post("/upload")
async def analyze_file(file: UploadFile = File(...)):
    contents = await file.read()
    df = pd.read_excel(io.BytesIO(contents))

    subjects = []
    for _, row in df.iterrows():
        grades = [
            int(float(x)) if pd.notnull(x) else 0
            for x in row.iloc[1:5]
        ]
        subjects.append(Subject(name=str(row.iloc[0]), grades=grades))

    return calculate_analysis(subjects)

@app.post("/chat")
async def chat_with_ai(msg: ChatMessage):
    try:
        api_key = os.environ.get("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY не установлен")

        client = Groq(api_key=api_key)

        if msg.grades_context:
            system_prompt = f"""
Ты помощник ученика 10 класса.

Вот его оценки:
{msg.grades_context}

Анализируй:
- слабые предметы
- сильные стороны
- давай конкретные советы как поднять оценки
"""
        else:
            system_prompt = "Ты помощник ученика 10 класса. Помогай с учёбой."

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": msg.message}
            ]
        )

        return {"reply": response.choices[0].message.content}

    except Exception as e:
        return {"reply": f"Ошибка: {str(e)}"}

# -------------------- RUN --------------------

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)