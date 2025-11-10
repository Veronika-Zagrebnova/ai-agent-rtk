import asyncio
import os
from typing import TypedDict, Dict, Any
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
import requests
import json

load_dotenv()

def get_openrouter_llm():
    return ChatOpenAI(
        model='deepseek/deepseek-chat-v3.1',
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0
    )

class ExchangeRate(TypedDict):
    from_currency: str #ИЗ какой валюты переводим
    to_currency: str #К какой валюте приводим
    amount: float

class ExchangeRateState(TypedDict):
    user_question: str
    from_currency: str
    to_currency: str
    amount: float
    extracted_currency_data: Dict[str, Any]
    currency_data_json: ExchangeRate
    answer: str


def get_currency_node(state: ExchangeRateState) -> ExchangeRateState:
    llm = get_openrouter_llm()

    prompt = PromptTemplate(
        input_variables=["user_question"],

        template="""
        Из запроса пользователя ты должен получить ТОЛЬКО название валют и сумму. 
        Ты должен их преобразовать в стандартные трехбуквенные ISO-коды (USD, EUR, RUB и т.д.). 

        Ответ необходимо вернуть в JSON формате с полями, имеющими ключи "from_currency", "to_currency" и "amount".
        При этом, если сумма не указана в запросе явно, ПО УМОЛЧАНИЮ ставь amount равным единице.

        Например: 
        Запрос: "Какой курс рубля к доллару?", ответ: {{"from_currency": "RUB", "to_currency": "USD", "amount": 1}}
        Запрос: "Сколько стоит 2 евро в долларах", ответ: {{"from_currency": "EUR", "to_currency": "USD", "amount": 2}}.
        Запрос: "Переведи четыре дирхама в рубли", ответ: {{"from_currency": "AED", "to_currency": "RUB", "amount": 4}}

        Запрос: {user_question}
        Ответ:
"""
    )

    message = prompt.format(user_question=state['user_question'])
    response = llm.invoke(message)

    # return json.loads(response.content.strip())
    data = json.loads(response.content.strip('```json'))
    return {"from_currency": data['from_currency'], "to_currency": data['to_currency'], "amount": data['amount']}
    

def get_exchange_rate_node(state: ExchangeRateState) -> ExchangeRateState:
    api_key = os.getenv("EXCHANGE_RATE_API_KEY")
    url = f"https://v6.exchangerate-api.com/v6/{api_key}/pair/{state['from_currency']}/{state['to_currency']}/{state['amount']}"

    response = requests.get(url)
    currency_data = response.json()
    return {"extracted_currency_data": currency_data}

def parse_exchange_rate_node(state: ExchangeRateState) -> ExchangeRateState:
    currency_data = state['extracted_currency_data']
    
    parsed_data = ExchangeRate(
        from_currency=currency_data['base_code'],
        to_currency=currency_data['target_code'],
        amount=currency_data['conversion_result']
    )
    return {'currency_data_json': parsed_data}

def create_answer_currency_node(state: ExchangeRateState) -> ExchangeRateState:
    llm = get_openrouter_llm()

    currency_data = state['currency_data_json']
    question = state["user_question"]

    prompt = PromptTemplate(
        input_variables=["from_currency", "to_currency", "amount", "user_question"],
        template="""
        На основе предоставленных данных о курсе валют сформулируй ответ на вопрос пользователя.
        Данные о курсах валют:
        Из какой валюты переводим: {from_currency}
        В какую валюту переводим: {to_currency}
        Курс/итог: {amount}

        Вопрос пользователя: {user_question}
        Ответ:
"""
    )

    message = prompt.format(
        from_currency=currency_data['from_currency'],
        to_currency=currency_data['to_currency'],
        amount=currency_data['amount'],
        user_question=question)
    
    response = llm.invoke(message)
    return {'answer': response.content.strip()}


def create_exchange_rate_workflow() -> StateGraph:
    workflow = StateGraph(ExchangeRateState)

    workflow.add_node("get_currency", get_currency_node)
    workflow.add_node("get_exchange_rate", get_exchange_rate_node)
    workflow.add_node("parse_exchange_rate", parse_exchange_rate_node)
    workflow.add_node("create_answer_currency", create_answer_currency_node)

    workflow.set_entry_point("get_currency")
    workflow.add_edge("get_currency", "get_exchange_rate")
    workflow.add_edge("get_exchange_rate", "parse_exchange_rate")
    workflow.add_edge("parse_exchange_rate", "create_answer_currency")
    workflow.add_edge("create_answer_currency", END)

    return workflow.compile()

def get_exchange_rate(question: str) -> str:
    workflow = create_exchange_rate_workflow()

    initial_state = {
        "user_question": question,
        "from_currency": "",
        "to_currency": "",
        "amount": 0.0,
        "extracted_currency_data": {},
        "currency_data_json": {},
        "answer": ""
    }

    result = workflow.invoke(initial_state)
    return result['answer']

