# YouTube Assistant (LangChain + Groq)

A Streamlit application that helps analyze and interact with YouTube content using LangChain and Groq.

## Features

* Ask questions about YouTube videos
* AI responses powered by Groq LLM
* Conversation memory stored locally
* Streamlit web interface

---

# Installation

## 1. Clone the repository

```
git clone https://github.com/YOUR_USERNAME/youtube-assistant.git
cd youtube-assistant
```

## 2. Create a virtual environment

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

## 3. Install dependencies

```
pip install -r requirements.txt
```

---

## 4. Setup environment variables

Create a `.env` file in the root folder.

Example:

```
GROQ_API_KEY=your_api_key_here
```

You can get an API key from Groq.

---

## 5. Run the Streamlit app

```
streamlit run main.py
```

---

# Project Structure

```
youtube-assistant/
│
├── main.py
├── langchain_helper.py
├── memory_store.json
├── requirements.txt
├── README.md
└── .env
```

---

# Notes

* The `.env` file is not included in the repository for security.
* Make sure to add your Groq API key before running the app.

---

# Technologies Used

* Python
* Streamlit
* LangChain
* Groq LLM
