# YouTube Assistant (LangChain + Groq)

A simple Streamlit web app that lets you ask questions about YouTube videos using LangChain and the Groq LLM.

## Features

* Ask questions about YouTube videos
* AI responses powered by Groq LLM
* Conversation memory stored locally
* Streamlit web interface

---

# Installation & Setup

## 1. Clone the repository

```
git clone https://github.com/assyifaraudina/youtube-assistant.git
```

## 2. Enter directory

```
cd youtube-assistant
```

## 3. Create a virtual environment

```
python -m venv venv
```

Activate it:

**Windows**

```
venv\Scripts\activate
```

**Mac/Linux**

```
source venv/bin/activate
```

---

## 4. Install dependencies

```
pip install -r requirements.txt
```

---

## 5. Setup environment variables

Create a `.env` file in the root folder, or rename the .env.example into .env and fill the Groq & Tavily API credentials.

Example:

```
GROQ_API_KEY=your_api_key_here
```

You can get an API key from Groq.

---

## 6. Run the Streamlit app

```
streamlit run main.py
```

---

# Notes

* The `.env` file is not included in the repository for security.
* Make sure to add your Groq API & Tavily API key before running the app.

---

# Technologies Used

* Python
* Streamlit
* LangChain
* Groq LLM
