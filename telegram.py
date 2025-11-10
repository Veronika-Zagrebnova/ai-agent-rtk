import telebot
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from desigion_making import execution, choise_correct_function

load_dotenv()

token = os.getenv("TELEGRAM_API_KEY")
bot = telebot.TeleBot(token)

def get_openrouter_llm():
    return ChatOpenAI(
        model='deepseek/deepseek-chat-v3.1',
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0
    )



    


@bot.message_handler(commands=["start"])
def start(message):
    bot.send_message(message.chat.id,"Здравствуйте! Чем могу помочь?")

@bot.message_handler(func=lambda message: True)
def send_message(message):
    print(message.text)
    category = choise_correct_function(message.text)
    answer = execution(category, message.text)
    bot.send_message(message.chat.id, answer)

bot.polling(none_stop=True)