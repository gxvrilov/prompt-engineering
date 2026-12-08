"""Yandex Search API: XML → источники → function calling → structured output."""

from __future__ import annotations

import base64
import binascii
import json
import os
import xml.etree.ElementTree as ET
from datetime import datetime
from zoneinfo import ZoneInfo
from urllib.parse import urlsplit
import httpx

if __package__:
    from .web_schema import SearchResults, WebAnswer, write_web_answer
else:
    from web_schema import SearchResults, WebAnswer, write_web_answer

ENDPOINT = "https://searchapi.api.cloud.yandex.net/v2/web/search"

def element_text(element):
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def parse_results(raw_data: str, query: str) -> dict:
    try:
        xml = base64.b64decode(raw_data, validate=True)
        root = ET.fromstring(xml)
    except (ValueError, binascii.Error, ET.ParseError) as error:
        raise ValueError("Yandex вернул некорректный Base64 или XML.") from error
    error = root.find(".//error")
    if error is not None:
        raise RuntimeError(f"Ошибка поиска в XML: code={error.get('code', '?')}; {element_text(error)[:400]}")
    sources, seen = [], set()
    for doc in root.findall(".//doc"):
        url = element_text(doc.find("url"))
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.netloc or url in seen:
            continue
        seen.add(url)
        excerpts = [element_text(p) for p in doc.findall(".//passage") if element_text(p)]
        if not excerpts:
            headline = element_text(doc.find("headline"))
            if headline:
                excerpts.append(headline)
        sources.append({
            "title": element_text(doc.find("title")) or "Без заголовка",
            "url": url,
            "published_date": None,
            "excerpts": excerpts,
        })
    return {"query": query, "sources": sources}


def search_yandex_raw(query: str, *, api_key: str, folder_id: str, transport=None) -> dict:
    if not query.strip() or not api_key.strip() or not folder_id.strip():
        raise ValueError("Нужны непустые query, API-ключ и folder_id.")
    with httpx.Client(timeout=httpx.Timeout(45, connect=10), transport=transport) as client:
        response = client.post(
            ENDPOINT,
            headers={"Authorization": f"Api-Key {api_key.strip()}"},
            json={
                "query": {"searchType": "SEARCH_TYPE_RU", "queryText": query.strip()},
                "folderId": folder_id.strip(),
                "responseFormat": "FORMAT_XML",
                "groupSpec": {"groupMode": "GROUP_MODE_FLAT", "groupsOnPage": "3", "docsInGroup": "1"},
                "maxPassages": "3",
            },
        )
    if response.status_code != 200:
        try:
            data = response.json()
            message = str(data.get("message", "")) if isinstance(data, dict) else ""
        except ValueError:
            message = "Ответ не JSON; возможна сетевая блокировка."
        message = " ".join(message.split()).replace(api_key.strip(), "[скрыто]")[:600]
        raise RuntimeError(f"Yandex HTTP {response.status_code}: {message}")
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("rawData"), str):
        raise ValueError("В ответе Yandex нет строки rawData с результатами поиска.")
    return parse_results(data["rawData"], query.strip())


SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "Найти актуальные сведения через Yandex Search API; получить URL и фрагменты страниц.",
        "strict": True,
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"], "additionalProperties": False},
    },
}


def search_yandex(query: str, *, api_key: str | None = None,
                  folder_id: str | None = None, transport=None) -> SearchResults:
    key = api_key or os.environ.get("YANDEX_API_KEY", "")
    folder = folder_id or os.environ.get("YANDEX_FOLDER_ID", "")
    data = search_yandex_raw(query, api_key=key, folder_id=folder, transport=transport)
    return SearchResults.model_validate(data)


def run_yandex_turn(client, question: str, *, yandex_key: str | None = None, folder_id: str | None = None,
                 model: str = "cloud/openai/gpt-4.1-mini") -> tuple[WebAnswer, SearchResults]:
    today = datetime.now(ZoneInfo("Europe/Moscow")).date().isoformat()
    messages = [
        {"role": "system", "content": f"Сегодня {today}. Вызови search_web один раз. Сформулируй запрос по вопросу пользователя."},
        {"role": "user", "content": question},
    ]
    decision = client.chat.completions.create(
        model=model, messages=messages, tools=[SEARCH_TOOL],
        tool_choice={"type": "function", "function": {"name": "search_web"}},
        parallel_tool_calls=False, max_tokens=180, temperature=0,
    )
    message = decision.choices[0].message
    calls = message.tool_calls or []
    if len(calls) != 1 or calls[0].function.name != "search_web":
        raise ValueError("Прокси не вернул ровно один настоящий tool_call search_web. Яндекс не вызывалась.")
    call = calls[0]
    arguments = json.loads(call.function.arguments)
    if not isinstance(arguments, dict) or set(arguments) != {"query"} or not isinstance(arguments["query"], str):
        raise ValueError("Некорректные аргументы search_web. Яндекс не вызывалась.")
    results = search_yandex(arguments["query"], api_key=yandex_key, folder_id=folder_id)
    messages.append(message.model_dump(exclude_none=True))
    messages.append({"role": "tool", "tool_call_id": call.id, "content": results.model_dump_json()})
    return write_web_answer(client, question, results, model=model, messages=messages), results


