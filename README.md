# Анализ кредитных рисков юрлиц

Учебный проект. Загружает финансовые и юридические PDF с текстовым слоем, строит граф связей и формирует отчёт о рисках со ссылками на страницы.

## Запуск

Нужны Python 3.12 и запущенная Ollama. Загрузите модели командой `ollama pull qwen2.5:7b` и `ollama pull bge-m3`.

В PowerShell из папки проекта выполните:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Откройте [приложение](http://127.0.0.1:8501) и нажмите **Запустить на примере**. Для своих PDF укажите название компании как в документах.

Если Ollama работает на другом адресе, задайте `OLLAMA_URL` перед запуском Streamlit.
