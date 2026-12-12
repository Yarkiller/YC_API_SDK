import os
from dotenv import load_dotenv
from datasets import load_dataset
from pydantic import BaseModel, Field
from yandex_ai_studio_sdk.auth import APIKeyAuth
from yandex_ai_studio_sdk import AIStudio


load_dotenv()

YANDEX_API_KEY = os.environ["YANDEX_API_KEY"]
YANDEX_FOLDER_ID = os.environ["YANDEX_FOLDER_ID"]


class Ner(BaseModel):
    """Модель для извлечения информации из текста."""

    city: str | None = Field(None, description="Город; null, если не найден")
    process_number: str | None = Field(
        None, description="Номер дела; null, если не найден"
    )
    accused: str | None = Field(
        None, description="Обвиняемый или ответчик; null, если не найден"
    )
    judge: str | None = Field(None, description="Судья; null, если не найден")
    penalty: str | None = Field(
        None, description="Штраф или наказание; null, если не найдено"
    )


key = APIKeyAuth(api_key=YANDEX_API_KEY)
sdk = AIStudio(folder_id=YANDEX_FOLDER_ID, auth=key)
model = sdk.models.completions("yandexgpt")
model = model.configure(
    temperature=0.1,
    max_tokens=1000,
    response_format=Ner
)
docs = load_dataset(
    "TryDotAtwo/russian-legal-ner",
    split="test",
)

wrong_doc = """
ИНН-0562043725,

КПП-057001001,

БИК-048209001,

р/с 40101810600000010021.

КБК - 20411612000010000140.

Копию настоящего постановления направить заинтересованным лицам.

Постановление может быть обжаловано в соответствии со ст.30.1 КоАП РФ в Федеральный суд района через мирового судью в течении 10-суток со дня вручения или получения копии постановления.

Мировой судья
"""
PROMPT = """
"Extract the following information from the text: city, process_number, accused, judge, penalty. If any of these fields are not found, return null for that field."""

with open("output.jsonl", "w", encoding="utf-8") as file:
    for i in range(10):
        result = model.run(
            f"{PROMPT}: {docs[i]["text"]}"
        )

        print(result.text)
        file.write(result.text + "\n")

# +++++++++++++++++++++++++++++++++wrong_doc+++++++++++++++++++++++++++++++++++++
wrong_result = model.run(f"{PROMPT}: {wrong_doc}")
print(wrong_result.text)
# {
#     "accused": null,
#     "city": null,
#     "judge": "мировой судья",
#     "penalty": null,
#     "process_number": null,
# }

PROMPT = """
Ты — система извлечения сущностей из российских судебных документов.
Верни только JSON без пояснений и markdown.

Извлеки поля:
- city: город или населённый пункт, указанный в документе. Не извлекай район или область, если города нет.
- process_number: номер дела, включая буквы, дефисы и слэши. Не путать с номером постановления.
- accused: физическое или юридическое лицо, которое обвиняется или является ответчиком. Не извлекай предмет договора.
- judge: фамилия и инициалы или полное имя судьи. Если указана только должность «мировой судья», «судья» без ФИО — верни null. Никогда не возвращай должность вместо имени.
- penalty: конкретный штраф, сумма, вид или размер наказания. Не возвращай номер статьи или ссылку на КоАП.

Правила:
1. Если значение действительно отсутствует, верни null.
2. Не выдумывай и не подставляй значения из общих знаний.
3. Не используй должности, заголовки и названия органов как значения полей.
4. Если значение есть в тексте в форме <...> или пропущено, считай его отсутствующим.
5. Соблюдай схему JSON.
"""
fix_result = model.run(f"{PROMPT}: {wrong_doc}")
print(fix_result.text)
# {
#     "accused": null,
#     "city": null,
#     "judge": null,
#     "penalty": null,
#     "process_number": null,
# }
