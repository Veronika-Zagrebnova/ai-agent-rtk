import asyncio
import os
from typing import TypedDict, Dict, Any
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
import requests


load_dotenv()

#подключение к ллм
def get_openrouter_llm():
    return ChatOpenAI(
        model='deepseek/deepseek-chat-v3.1',
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0
    )

# словарь, который описывает выходные параметры json-файла с Weatherstack
class CityWeather(TypedDict):
    city: str
    localtime: str
    temperature: float
    wind_speed: float
    pressure: float
    humidity: float
    cloudcover: float

# словарь, который описывает состояние обработки запроса
class WeatherState(TypedDict):
    user_question: str
    city: str
    extracted_weather_data: Dict[str, Any]
    weather_data_json: CityWeather
    answer: str

# ф-я ,получающая город из запроса пользователя
def get_city_weather_node(state: WeatherState) -> WeatherState:
    llm = get_openrouter_llm()

    prompt = PromptTemplate(
        input_variables=["question"],
        template="""
        Из запроса пользователя ты должен получить ТОЛЬКО название города.
        Запрос: {question}
        
        Название города:
"""
    )

    message = prompt.format(question=state['user_question'])
    response = llm.invoke(message)
    return {"city": response.content.strip()}

# ф-я, получающая данные о погоде в json-формате
def get_weatherstack_node(state: WeatherState) -> WeatherState:
    api_key = os.getenv("WEATHER_API_KEY")
    url = "https://api.weatherstack.com/current"
    params = {
        'access_key': api_key,
        'query': state["city"],
        'units': 'm'  
    }

    response = requests.get(url, params=params)

    weather_data = response.json()
    return {"extracted_weather_data": weather_data}

# ф-я, которая парсит json, создает словарь CityWeather
def parse_weather_data_node(state: WeatherState) -> WeatherState:
    weather_data = state['extracted_weather_data']
    current = weather_data['current']
    location = weather_data['location']

    parsed_data = CityWeather(
        city=location['name'],
        localtime=location['localtime'],
        temperature=current['temperature'],
        wind_speed=current['wind_speed'],
        pressure=current['pressure'],
        humidity=current['humidity'],
        cloudcover=current['cloudcover']
    )

    return {"weather_data_json": parsed_data}

# ф-я, которая генерирует итоговый ответ на основе полученных данных и на основе вопроса пользователя
def create_answer_weather_node(state: WeatherState) -> WeatherState:
    llm = get_openrouter_llm()

    weather_data = state['weather_data_json']
    question = state['user_question']

    prompt = PromptTemplate(
        input_variables=["city", "localtime", "temperature", "wind_speed", "pressure", "humidity", "cloudcover", "user_question"],
        template="""
        На основе предоставленных данных о погоде сформулируй ответ на вопрос пользователя.
        Данные о погоде: 
        Название города: {city}
        Местное время: {localtime}
        Температура: {temperature}
        Скорость ветра: {wind_speed}
        Давление: {pressure}
        Влажность: {humidity}
        Облачность: {cloudcover}

        Вопрос пользователя: {user_question}

        Ответ:
"""
    )

    message = prompt.format(
        city=weather_data['city'], 
        localtime=weather_data['localtime'], 
        temperature=weather_data['temperature'],
        wind_speed=weather_data['wind_speed'], 
        pressure=weather_data['pressure'], 
        humidity=weather_data['humidity'],
        cloudcover=weather_data['cloudcover'], 
        user_question=question)
    
    response = llm.invoke(message)
    return {"answer": response.content.strip()}

# создание графовой структуры - определяются узлы графа и порядок их исполнения
def create_weather_workflow() -> StateGraph:
    workflow = StateGraph(WeatherState)

    workflow.add_node("get_city_weather", get_city_weather_node)
    workflow.add_node("get_weatherstack", get_weatherstack_node)
    workflow.add_node("parse_weather_data", parse_weather_data_node)
    workflow.add_node("create_answer_weather", create_answer_weather_node)

    workflow.set_entry_point("get_city_weather")
    workflow.add_edge("get_city_weather", "get_weatherstack")
    workflow.add_edge("get_weatherstack", "parse_weather_data")
    workflow.add_edge("parse_weather_data", "create_answer_weather")
    workflow.add_edge("create_answer_weather", END)

    return workflow.compile()

# основная ф-я, которая запускает процесс исполнения всех узлов  
def get_weather(question: str) -> str:
    workflow = create_weather_workflow()

    initial_state = {
        "user_question": question,
        "city": "",
        "extracted_weather_data": {},
        "weather_data_json": {},
        "answer": ""
    }

    result = workflow.invoke(initial_state)
    return result["answer"]




# def final_answer_weather(question: str):
#     city = get_city_weather(question=question)

#     weather_data = get_weatherstack(city=city)

#     weather_data_json = parse_weather_data(weather_data=weather_data)

#     answer = create_answer_weather(weather_data=weather_data_json, user_question=question)

#     print(answer)

# question = "Какая погода сейчас в Париже?"
# final_answer_weather(question=question)


# class WeatherAgent:
#     def __init__(self, model_name='deepseek/deepseek-v3.2-exp', temperature: float = 0.1, api_key=os.getenv("OPENROUTER_API_KEY")):
#         self.llm = ChatOpenAI(model=model_name, temperature=temperature, base_url="https://openrouter.ai/api/v1", api_key=api_key)
#         self.weather = self._get_weather()

#     def _create_weather(self) -> StateGraph:
#         weather = StateGraph(CityWeather)

#         weather.add_node("city_weather", self._get_city_weather)
#         weather.add_node("weatehrstack_info", self._get_weatherstack)
#         weather.add_node("parse_weather_data", self._parse_weather_data)
#         weather.add_node("create_answer_weather", self._create_answer_weather)

#         weather.set_entry_point("city_weather")
#         weather.add_edge("weatehrstack_info")
#         weather.add_edge("parse_weather_data")
#         weather.add_edge("create_answer_weather", END)

#         return weather.compile()
    
#     def _get_city_weather(self, state: CityWeather):
#         prompt = PromptTemplate(
#         input_variables=["user_question"],
#         template="""
#         Из вопроса пользователя ты должен получить ТОЛЬКО название города.
#         Вопрос: {user_question}
        
#         Название города:
# """
#     )

#         message = prompt.format(question=state["user_question"])
#         response = self.llm.ainvoke(message)
#         state["city"] = response.content
#         return response.content
        
#     def _get_weatherstack(self, state: CityWeather):
#         api_key = os.getenv("WEATHER_API")
#         url = "https://api.weatherstack.com/current"
#         params = {
#             'access_key': api_key,
#             'query': state["city"],
#             'units': 'm'  
#         }
#         response = requests.get(url, params=params).json
#         state["localtime"] = response[]



#     response = requests.get(url, params=params)
#     def _parse_weather_data(self):
#         pass

#     def _create_answer_weather(self):
#         pass

#     def start(self, question: str):
#         initial_state = {
#             "city": "",
#             "localtime": "",
#             "temperature": 0.0,
#             "wind_speed": 0.0,
#             "pressure": 0.0,
#             "humidity": 0.0,
#             "cloudcover": 0.0,
#             "user_question": question
#         }

#         # Запускаем рабочий процесс
#         result = self.weather.ainvoke(initial_state)

        

# class WeatherAgent:
#     def __init__(self, model_name='deepseek/deepseek-v3.2-exp', temperature: float = 0.1, api_key=os.getenv("OPENROUTER_API_KEY")):
#         self.llm = ChatOpenAI(model=model_name, temperature=temperature, base_url="https://openrouter.ai/api/v1", api_key=api_key)
#         self.weather = self._get_weather()

#     def _get_weather(self) -> StateGraph:
#         weather = StateGraph(State)

#         weather.add_node("city_weather", self._get_city_weather)
#         weather.add_node("temperature_weather", self._get_temperature_weather)

#         weather.set_entry_point("city_weather")
#         weather.add_edge("temperature_weather", END)

#         return weather.compile()

    




# CATEGORIES =[
#     "2D-аниматор", "3D-аниматор", "3D-моделлер", 
#     "Бизнес-аналитик", "Блокчейн-разработчик"
# ]

# class JobType(Enum):
#     PROJECT = "проектная работа"
#     PERMANENT = "постоянная работа"


# class SearchType(Enum):
#     LOOKING_FOR_WORK = "поиск работы"
#     LOOKING_FOR_PERFORMER = "поиск исполнителя"

# class State(TypedDict):
#     description: str
#     job_type: str
#     category: str 
#     search_type: str 
#     confidence_scores: dict[str, float]
#     processed: bool

# class VacancyClassificationAgent:
#     def __init__(self, model_name='deepseek/deepseek-v3.2-exp', temperature: float = 0.1, api_key=os.getenv("OPENROUTER_API_KEY")):
#         self.llm = ChatOpenAI(model=model_name, temperature=temperature, base_url="https://openrouter.ai/api/v1", api_key=api_key)
#         self.workflow = self._create_workflow()

#     def _create_workflow(self) -> StateGraph:
#         workflow = StateGraph(State)
#          # Добавляем узлы в граф
#         workflow.add_node("job_type_classification", self._classify_job_type)
#         workflow.add_node("category_classification", self._classify_category)
#         workflow.add_node("search_type_classification", self._classify_search_type)
#         workflow.add_node("confidence_calculation", self._calculate_confidence)

#         # Определяем последовательность выполнения узлов
#         workflow.set_entry_point("job_type_classification")
#         workflow.add_edge("job_type_classification", "category_classification")
#         workflow.add_edge("category_classification", "search_type_classification")
#         workflow.add_edge("search_type_classification", "confidence_calculation")
#         workflow.add_edge("confidence_calculation", END)

#         return workflow.compile()
    
#     async def _classify_job_type(self, state: State) -> Dict[str, Any]:
#         """Узел для определения типа работы: проектная или постоянная"""
#         prompt = PromptTemplate(
#             input_variables=["description"],
#             template="""
#             Проанализируй следующее описание и определи тип работы.

#             Описание: {description}

#             Ответь только одним из двух вариантов:
#             - "проектная работа" - если это временная задача, проект, фриланс, разовая работа
#             - "постоянная работа" - если это постоянная должность, штатная позиция, долгосрочное трудоустройство

#             Тип работы:
#             """
#         )

#         message = HumanMessage(content=prompt.format(description=state["description"]))
#         response = await self.llm.ainvoke([message])
#         job_type = response.content.strip().lower()

#         # Нормализуем ответ
#         if "проектная" in job_type or "проект" in job_type or "фриланс" in job_type:
#             job_type = JobType.PROJECT.value
#         else:
#             job_type = JobType.PERMANENT.value

#         return {"job_type": job_type}
    
#     async def _classify_category(self, state: State) -> Dict[str, Any]:
#         """Узел для определения категории профессии"""
#         categories_str = "\n".join([f"- {cat}" for cat in CATEGORIES])

#         prompt = PromptTemplate(
#             input_variables=["description", "categories"],
#             template="""
#             Проанализируй описание вакансии/услуги и определи наиболее подходящую категорию из списка.

#             Описание: {description}

#             Доступные категории:
#             {categories}

#             Выбери ТОЧНО одну категорию из списка выше, которая лучше всего соответствует описанию.
#             Ответь только названием категории без дополнительных пояснений.

#             Категория:
#             """
#         )

#         message = HumanMessage(content=prompt.format(
#             description=state["description"],
#             categories=categories_str
#         ))
#         response = await self.llm.ainvoke([message])
#         category = response.content.strip()

#         # Проверяем, есть ли категория в списке доступных
#         if category not in CATEGORIES:
#             # Ищем наиболее похожую категорию
#             category = self._find_closest_category(category)

#         return {"category": category}
    
#     async def _classify_search_type(self, state: State) -> Dict[str, Any]:
#         """Узел для определения типа поиска"""
#         prompt = PromptTemplate(
#             input_variables=["description"],
#             template="""
#             Проанализируй описание и определи, кто и что ищет.

#             Описание: {description}

#             Ответь только одним из двух вариантов:
#             - "поиск работы" - если соискатель ищет работу/заказы
#             - "поиск исполнителя" - если работодатель/заказчик ищет исполнителя

#             Обрати внимание на ключевые слова:
#             - "ищу работу", "резюме", "хочу работать" = поиск работы
#             - "требуется", "ищем", "вакансия", "нужен специалист" = поиск исполнителя

#             Тип поиска:
#             """
#         )

#         message = HumanMessage(content=prompt.format(description=state["description"]))
#         response = await self.llm.ainvoke([message])
#         search_type = response.content.strip().lower()

#         # Нормализуем ответ
#         if "поиск работы" in search_type or "ищу работу" in search_type:
#             search_type = SearchType.LOOKING_FOR_WORK.value
#         else:
#             search_type = SearchType.LOOKING_FOR_PERFORMER.value

#         return {"search_type": search_type}
    
#     async def _calculate_confidence(self, state: State) -> Dict[str, Any]:
#         """Узел для расчета уровня уверенности в классификации"""
#         prompt = PromptTemplate(
#             input_variables=["description", "job_type", "category", "search_type"],
#             template="""
#             Оцени уверенность классификации по шкале от 0.0 до 1.0 для каждого параметра:

#             Описание: {description}
#             Тип работы: {job_type}
#             Категория: {category}
#             Тип поиска: {search_type}

#             Ответь в формате JSON:
#             {{
#                 "job_type_confidence": 0.0-1.0,
#                 "category_confidence": 0.0-1.0,
#                 "search_type_confidence": 0.0-1.0
#             }}
#             """
#         )

#         message = HumanMessage(content=prompt.format(
#             description=state["description"],
#             job_type=state["job_type"],
#             category=state["category"],
#             search_type=state["search_type"]
#         ))
#         response = await self.llm.ainvoke([message])

#         try:
#             confidence_scores = json.loads(response.content.strip())
#         except:
#             # Fallback значения если парсинг не удался
#             confidence_scores = {
#                 "job_type_confidence": 0.7,
#                 "category_confidence": 0.7,
#                 "search_type_confidence": 0.7
#             }

#         return {
#             "confidence_scores": confidence_scores,
#             "processed": True
#         }
    

#     def _find_closest_category(self, predicted_category: str) -> str:
#         """Находит наиболее похожую категорию из списка доступных"""
#         # Простая эвристика поиска по вхождению ключевых слов
#         predicted_lower = predicted_category.lower()

#         for category in CATEGORIES:
#             category_lower = category.lower()
#             if predicted_lower in category_lower or category_lower in predicted_lower:
#                 return category

#         # Если ничего не найдено, возвращаем первую категорию как fallback
#         return CATEGORIES[0]

#     async def classify(self, description: str) -> Dict[str, Any]:
#         """Основной метод для классификации вакансии/услуги"""
#         initial_state = {
#             "description": description,
#             "job_type": "",
#             "category": "",
#             "search_type": "",
#             "confidence_scores": {},
#             "processed": False
#         }

#         # Запускаем рабочий процесс
#         result = await self.workflow.ainvoke(initial_state)

#         # Формируем итоговый ответ в формате JSON
#         classification_result = {
#             "job_type": result["job_type"],
#             "category": result["category"],
#             "search_type": result["search_type"],
#             "confidence_scores": result["confidence_scores"],
#             "success": result["processed"]
#         }

#         return classification_result


# async def main():
#     """Демонстрация работы агента"""
#     agent = VacancyClassificationAgent()

#     # Тестовые примеры
#     test_cases = [
#         "Требуется Python разработчик для создания веб-приложения на Django. Постоянная работа, полный рабочий день.",
#         "Ищу заказы на создание логотипов и фирменного стиля. Работаю в Adobe Illustrator.",
#         "Нужен 3D-аниматор для краткосрочного проекта создания рекламного ролика.",
#         "Резюме: опытный маркетолог, ищу удаленную работу в сфере digital-маркетинга",
#         "Ищем фронтенд-разработчика React в нашу команду на постоянную основе"
#     ]

#     #test_cases = []
#     print("Демонстрация работы агента классификации вакансий\n")

#     for i, description in enumerate(test_cases, 1):
#         print(f"Тест {i}:")
#         print(f"Описание: {description}")

#         try:
#             result = await agent.classify(description)
#             print("Результат классификации:")
#             print(json.dumps(result, ensure_ascii=False, indent=2))

#         except Exception as e:
#             print(f"Ошибка: {e}")

#         print("-" * 80)


# if __name__ == "__main__":
#     asyncio.run(main())