#!/usr/bin/env python3
"""
LLM Pipeline: Классификация отзывов через WormSoft API
=====================================================
Пайплайн: CSV-файл с отзывами → WormSoft LLM → структурированный JSON

Задача: определить тональность (positive/negative/neutral) и тему каждого отзыва.
"""

import csv
import json
import os
import sys
import time
import logging
from pathlib import Path
from dotenv import load_dotenv
import requests

# ──────────────────────────── Настройки ────────────────────────────
load_dotenv()
API_KEY = os.environ.get("WORMSOFT_API_KEY")  # ключ берём из переменной окружения
API_BASE_URL = os.environ.get("WORMSOFT_BASE_URL", "https://ai.wormsoft.ru/api/gpt")
API_MODEL = os.environ.get("WORMSOFT_MODEL", "qwen/qwen3.5-plus")

INPUT_CSV = os.environ.get("INPUT_CSV", "data/input.csv")
OUTPUT_JSON = os.environ.get("OUTPUT_JSON", "data/output.json")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "3"))
REQUEST_DELAY = float(os.environ.get("REQUEST_DELAY", "1.0"))

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

# ──────────────────────────── Логирование ──────────────────────────

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ──────────────────────────── Промпт ───────────────────────────────

SYSTEM_PROMPT = """
Ты — аналитик отзывов покупателей. Твоя задача — классифицировать каждый отзыв.

Для каждого отзыва определи:
1. sentiment — тональность: "positive", "negative" или "neutral"
2. theme — основная тема/категория товара
3. summary — краткое резюме отзыва в 1-2 предложениях
4. confidence — уверенность классификации от 0.0 до 1.0

Ответ должен быть строго в формате JSON (без markdown-обёрток, только чистый JSON).

Формат ответа для списка отзывов:
{
  "results": [
    {
      "id": <id отзыва>,
      "sentiment": "<positive/negative/neutral>",
      "theme": "<тема>",
      "summary": "<краткое резюме>",
      "confidence": <число от 0.0 до 1.0>
    }
  ]
}
"""

# ──────────────────────────── Функции ──────────────────────────────

def read_reviews(csv_path: str) -> list[dict]:
    """Читает отзывы из CSV-файла."""
    reviews = []
    path = Path(csv_path)
    if not path.exists():
        logger.error(f"Файл не найден: {csv_path}")
        sys.exit(1)

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            review_id = row.get("id", "").strip()
            text = row.get("review_text", "").strip()
            if review_id and text:
                reviews.append({"id": int(review_id), "review_text": text})

    logger.info(f"Прочитано {len(reviews)} отзывов из {csv_path}")
    return reviews


def build_user_prompt(reviews_batch: list[dict]) -> str:
    """Формирует пользовательский промпт из батча отзывов."""
    lines = ["Классифицируй следующие отзывы:\n"]
    for r in reviews_batch:
        lines.append(f"ID {r['id']}: {r['review_text']}")
        lines.append("")
    return "\n".join(lines)


def call_wormsoft_api(system_prompt: str, user_prompt: str) -> dict:
    """Отправляет запрос к WormSoft API и возвращает распарсенный JSON."""
    if not API_KEY:
        raise RuntimeError(
            "API-ключ не задан. Установите переменную окружения WORMSOFT_API_KEY."
        )

    url = f"{API_BASE_URL}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": API_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
    }

    logger.debug(f"Отправка запроса к {url} (model={API_MODEL})")
    response = requests.post(url, headers=headers, json=payload, timeout=120)
    response.raise_for_status()

    data = response.json()
    content = data["choices"][0]["message"]["content"]
    logger.debug(f"Сырой ответ LLM: {content[:300]}...")

    parsed = json.loads(content)
    return parsed


def classify_reviews(reviews: list[dict], batch_size: int = BATCH_SIZE) -> list[dict]:
    """Классифицирует отзывы батчами через WormSoft API."""
    all_results = []
    total = len(reviews)
    batches = [reviews[i : i + batch_size] for i in range(0, total, batch_size)]

    logger.info(f"Начинаю классификацию {total} отзывов ({len(batches)} батчей по {batch_size})")

    for idx, batch in enumerate(batches, start=1):
        ids_in_batch = [r["id"] for r in batch]
        logger.info(f"Батч {idx}/{len(batches)} — отзывы ID: {ids_in_batch}")

        user_prompt = build_user_prompt(batch)

        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                result = call_wormsoft_api(SYSTEM_PROMPT, user_prompt)
                batch_results = result.get("results", [])

                returned_ids = {r.get("id") for r in batch_results}
                expected_ids = set(ids_in_batch)
                if returned_ids != expected_ids:
                    logger.warning(f"Несовпадение ID: ожидались {expected_ids}, получены {returned_ids}. Попытка {attempt}/{max_retries}")
                    continue

                all_results.extend(batch_results)
                logger.info(f"  ✓ Обработано {len(batch_results)} отзывов в батче {idx}")
                break

            except Exception as e:
                logger.error(f"Ошибка (попытка {attempt}): {e}")
                if attempt == max_retries:
                    for r in batch:
                        all_results.append({
                            "id": r["id"],
                            "sentiment": "error",
                            "theme": "error",
                            "summary": f"Ошибка: {str(e)[:100]}",
                            "confidence": 0.0,
                        })

        if idx < len(batches):
            time.sleep(REQUEST_DELAY)

    return all_results


def save_results(results: list[dict], output_path: str) -> None:
    """Сохраняет результаты в JSON-файл."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "pipeline_info": {
            "model": API_MODEL,
            "total_reviews": len(results),
            "successful": sum(1 for r in results if r.get("sentiment") != "error"),
            "failed": sum(1 for r in results if r.get("sentiment") == "error"),
        },
        "results": sorted(results, key=lambda x: x.get("id", 0)),
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    logger.info(f"Результаты сохранены в {output_path}")


def print_summary(results: list[dict]) -> None:
    """Выводит краткую сводку в консоль."""
    sentiments = {"positive": 0, "negative": 0, "neutral": 0, "error": 0}
    themes: dict[str, int] = {}

    for r in results:
        s = r.get("sentiment", "error")
        sentiments[s] = sentiments.get(s, 0) + 1
        t = r.get("theme", "неизвестно")
        themes[t] = themes.get(t, 0) + 1

    print("\n" + "=" * 50)
    print("  СВОДКА РЕЗУЛЬТАТОВ КЛАССИФИКАЦИИ")
    print("=" * 50)
    print(f"\n  Всего отзывов: {len(results)}")
    print(f"  Успешно:       {sentiments.get('positive', 0) + sentiments.get('negative', 0) + sentiments.get('neutral', 0)}")
    print(f"  Ошибки:        {sentiments.get('error', 0)}")
    print("\n  Тональность:")
    for s in ["positive", "negative", "neutral", "error"]:
        count = sentiments.get(s, 0)
        bar = "█" * count
        print(f"    {s:>10}: {count:2d} {bar}")
    print("\n  Темы:")
    for theme, count in sorted(themes.items(), key=lambda x: -x[1]):
        print(f"    - {theme}: {count}")
    print("\n" + "=" * 50)


# ──────────────────────────── Точка входа ──────────────────────────

def main():
    logger.info("=== Запуск LLM-пайплайна классификации отзывов ===")
    reviews = read_reviews(INPUT_CSV)
    if not reviews:
        logger.error("Нет отзывов для обработки. Завершение.")
        sys.exit(1)

    results = classify_reviews(reviews, batch_size=BATCH_SIZE)
    save_results(results, OUTPUT_JSON)
    print_summary(results)
    logger.info("=== Пайплайн завершён ===")


if __name__ == "__main__":
    main()
