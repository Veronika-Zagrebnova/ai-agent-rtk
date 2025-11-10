import telebot
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from weather import get_weather
from rate import get_exchange_rate

load_dotenv()

def get_openrouter_llm():
    return ChatOpenAI(
        model='deepseek/deepseek-chat-v3.1',
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0
    )

def general_answer(question: str) -> str:
    llm = get_openrouter_llm()
    
    prompt = PromptTemplate(
        input_variables=["question"],
        template="""
        Ты - отзывчивый ассистент. Отвечай на вопрос пользователя точно, ёмко и дружелюбно. 

        Вопрос: {question}
        Ответ:
"""
    )
    message = prompt.format(question=question)
    response = llm.invoke(message)
    return response.content.strip()

def choise_correct_function(question: str) -> str:
    llm = get_openrouter_llm()

    prompt = PromptTemplate(
        input_variables=["question"],
        template="""
        Ты должен внимательно проанализировать запрос пользователя и определить, к какой категории он относится.
        Доступные категории:
        - "weatehr" - если в запросе говорится о погоде, прогнозе погоды, осадках, температуре и т.д.
        - "currency" - если в запросе говорится о валютах, курсе валют, переводе денег и т.д.
        - "general" - если запрос не подходит ни под одну из других категорий.

        В ответе ты должен указать ТОЛЬКО название категории ("weather", "currency", "general").

        Пример:
        Запрос: "Какой прогноз на сегодня в Санкт-Петербурге?", ответ: weather
        Запрос: "Будут ли осадки в Нью-Йорке?", ответ: weather
        Запрос: "Какой курс доллара к йену?", ответ: currency
        Запрос: "Сколько будет, если перевести 10 евро в юани?", ответ: currency
        Запрос: "Напиши рецепт шарлотки", ответ: general
        Запрос: "Что такое логарифм?", ответ: general

        Запрос пользователя: {question}

        Ответ:
"""
    )

    message = prompt.format(question=question)
    response = llm.invoke(message)
    category = response.content.strip()
    return category

def execution(category: str, question: str):
    if category == "weather":
        return get_weather(question)
    if category == "currency":
        return get_exchange_rate(question)
    if category == "general":
        return general_answer(question)


