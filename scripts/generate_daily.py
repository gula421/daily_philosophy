import json
import os
import time
from datetime import datetime
from pathlib import Path
from google import genai
from google.genai import types
from google.genai.errors import APIError

ROOT = Path(__file__).resolve().parent.parent
CURRICULUM_PATH = ROOT / "data" / "curriculum.json"
STATE_PATH = ROOT / "data" / "state.json"
LESSONS_DIR = ROOT / "data" / "lessons"

# 模型優先順序清單（主模型忙碌時會自動切換下一個）
MODELS_TO_TRY = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
]

# 重試參數設定
MAX_ROUNDS = 3          # 最多跑幾輪（每輪會依序試過 MODELS_TO_TRY）
WAIT_BETWEEN_MODELS = 5 # 切換下一個模型前等待秒數（避免瞬間拉高 RPM）
BASE_WAIT_SECONDS = 20  # 一整輪都失敗後的基礎等待秒數（會隨輪數倍增：20s -> 40s -> 60s）

LESSON_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "day": {"type": "INTEGER"},
        "week": {"type": "INTEGER"},
        "is_review_day": {"type": "BOOLEAN"},
        "date": {"type": "STRING"},
        "philosopher": {"type": "STRING"},
        "theme_de": {"type": "STRING"},
        "theme_zh": {"type": "STRING"},
        "quote_de": {"type": "STRING", "description": "Authentic short German quote or closely adapted B2 sentence"},
        "quote_source": {"type": "STRING", "description": "Book title or origin (e.g. Also sprach Zarathustra)"},
        "quote_zh": {"type": "STRING", "description": "Natural Traditional Chinese translation"},
        "plain_explanation_de": {"type": "STRING", "description": "3 short, clear sentences in B1-B2 German explaining the idea"},
        "plain_explanation_zh": {"type": "STRING", "description": "Traditional Chinese translation of the explanation"},
        "grammar_points": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "structure": {"type": "STRING", "description": "e.g. Genitiv / Konjunktiv II / Reflexivverb"},
                    "example_from_quote": {"type": "STRING"},
                    "explanation_zh": {"type": "STRING"}
                },
                "required": ["structure", "example_from_quote", "explanation_zh"]
            }
        },
        "lexical_chunks": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "chunk_de": {"type": "STRING", "description": "Include article/case/preposition, e.g. sich (Gen.) bedienen"},
                    "meaning_zh": {"type": "STRING"},
                    "example_de": {"type": "STRING"},
                    "example_zh": {"type": "STRING"}
                },
                "required": ["chunk_de", "meaning_zh", "example_de", "example_zh"]
            }
        },
        "cross_cultural": {
            "type": "OBJECT",
            "properties": {
                "culture": {"type": "STRING"},
                "concept": {"type": "STRING"},
                "comparison_zh": {"type": "STRING"},
                "contrast_sentence_de": {"type": "STRING", "description": "One short B1-B2 German sentence contrasting both ideas"}
            },
            "required": ["culture", "concept", "comparison_zh", "contrast_sentence_de"]
        },
        "micro_exercise": {
            "type": "OBJECT",
            "properties": {
                "prompt_zh": {"type": "STRING"},
                "question_de": {"type": "STRING", "description": "Fill-in-the-blank or rewrite prompt"},
                "answer_de": {"type": "STRING"},
                "explanation_zh": {"type": "STRING"}
            },
            "required": ["prompt_zh", "question_de", "answer_de", "explanation_zh"]
        }
    },
    "required": [
        "day", "week", "is_review_day", "date", "philosopher",
        "theme_de", "theme_zh", "quote_de", "quote_source", "quote_zh",
        "plain_explanation_de", "plain_explanation_zh", "grammar_points",
        "lexical_chunks", "cross_cultural", "micro_exercise"
    ]
}

def load_state():
    if not STATE_PATH.exists():
        return {"current_day": 1}
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))

def save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

def generate_with_fallback(client: genai.Client, prompt: str) -> tuple[str, str]:
    """依序嘗試多個模型；若遇 503/429 等暫時性錯誤則切換模型並於每輪間等待重試。"""
    last_error = None
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=LESSON_SCHEMA,
        temperature=0.7
    )

    for round_idx in range(1, MAX_ROUNDS + 1):
        print(f"=== Generation round {round_idx}/{MAX_ROUNDS} ===")
        for model_name in MODELS_TO_TRY:
            try:
                print(f"Trying model: {model_name} ...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config
                )
                if response.text:
                    print(f"Success with model: {model_name}")
                    return response.text, model_name
            except APIError as e:
                last_error = e
                code = getattr(e, "code", None)
                msg = str(e)
                is_retryable = code in (429, 500, 503, 504) or any(
                    k in msg.upper() for k in ("503", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "OVERLOADED")
                )
                print(f"Model {model_name} failed (code={code}): {msg}")
                if not is_retryable:
                    # 非暫時性錯誤（例如 API Key 無效或 Schema 錯誤），直接拋出
                    raise
                print(f"Waiting {WAIT_BETWEEN_MODELS}s before trying next model...")
                time.sleep(WAIT_BETWEEN_MODELS)
            except Exception as e:
                last_error = e
                print(f"Unexpected error with {model_name}: {e}")
                print(f"Waiting {WAIT_BETWEEN_MODELS}s before trying next model...")
                time.sleep(WAIT_BETWEEN_MODELS)

        if round_idx < MAX_ROUNDS:
            wait_sec = BASE_WAIT_SECONDS * round_idx
            print(f"All models failed in round {round_idx}. Sleeping {wait_sec}s before next round...")
            time.sleep(wait_sec)

    raise RuntimeError(f"Failed to generate lesson after {MAX_ROUNDS} rounds. Last error: {last_error}")

def main():
    LESSONS_DIR.mkdir(parents=True, exist_ok=True)
    curriculum = json.loads(CURRICULUM_PATH.read_text(encoding="utf-8"))
    state = load_state()

    day_num = state["current_day"]
    total_days = curriculum["total_weeks"] * curriculum["days_per_week"]

    if day_num > total_days:
        print(f"Curriculum completed ({total_days} days).")
        return

    week_idx = (day_num - 1) // 7
    day_in_week_idx = (day_num - 1) % 7
    week_info = curriculum["weeks"][week_idx]
    angle = week_info["daily_angles"][day_in_week_idx]
    is_review = (day_in_week_idx == 6)
    today_str = datetime.now().strftime("%Y-%m-%d")

    prompt = f"""
你是一位精通德語教學 (CEFR B1-B2) 與東西方哲學的專家。
請為「第 {day_num} 天（第 {week_info['week']} 週，本週第 {day_in_week_idx + 1} 天）」生成一篇每日德文哲學微學習卡片。

【本日課程資訊】
- 階段：{week_info['phase']}
- 哲學家：{week_info['philosopher']}
- 核心德文主題：{week_info['theme_de']} ({week_info['theme_zh']})
- 今日切入角度：{angle}
- 語法訓練重點：{week_info['focus_grammar']}
- 跨文化對照：{week_info['comparison_culture']} —— {week_info['comparison_concept']}
- 是否為週日回顧日：{"是（請整合本週核心概念，提供一句總結性金句與綜合練習）" if is_review else "否"}

【內容要求】
1. 對象是德文 B1-B2 程度、但完全不懂哲學的台灣學習者。所有中文解釋請使用**繁體中文**。
2. quote_de 必須是簡短精煉（不超過 25 字）且忠於該哲學家思想的德文原句（或貼近原意的簡化版）。
3. grammar_points 提供 2 個最值得 B2 學習者注意的文法結構。
4. lexical_chunks 提供 3 個高實用度的德文詞塊（務必標出冠詞或支配格位）。
5. micro_exercise 設計一個 1 分鐘內可完成的填空或句子改寫練習。
"""

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    raw_text, used_model = generate_with_fallback(client, prompt)

    lesson_data = json.loads(raw_text)
    lesson_data["day"] = day_num
    lesson_data["week"] = week_info["week"]
    lesson_data["is_review_day"] = is_review
    lesson_data["date"] = today_str
    lesson_data["generated_by"] = used_model  # 方便之後追蹤是哪個模型生成的

    output_file = LESSONS_DIR / f"day_{day_num:03d}.json"
    output_file.write_text(json.dumps(lesson_data, indent=2, ensure_ascii=False), encoding="utf-8")

    index_file = LESSONS_DIR / "index.json"
    index_data = json.loads(index_file.read_text(encoding="utf-8")) if index_file.exists() else {"days": []}
    index_data["days"].append({
        "day": day_num,
        "week": week_info["week"],
        "date": today_str,
        "philosopher": week_info["philosopher"],
        "theme_de": week_info["theme_de"],
        "file": f"day_{day_num:03d}.json"
    })
    index_data["latest_day"] = day_num
    index_file.write_text(json.dumps(index_data, indent=2, ensure_ascii=False), encoding="utf-8")

    state["current_day"] = day_num + 1
    save_state(state)
    print(f"Successfully generated {output_file} using {used_model}")

if __name__ == "__main__":
    main()