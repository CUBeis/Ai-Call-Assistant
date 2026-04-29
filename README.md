# AI Call Center Assistant 🎧🤖

A local, prototype AI Call Center Assistant built to transcribe customer issues, retrieve internal company solutions, and suggest step-by-step guidance for support agents using **Egyptian Arabic**.

This project utilizes a powerful pipeline consisting of **Speech-to-Text (STT)**, **Retrieval-Augmented Generation (RAG)**, and **Large Language Models (LLMs)**.

## 🌟 Features
- **Multimodal Input**: Agents can record audio directly from the microphone, upload audio files (`.wav`, `.mp3`, `.m4a`, etc.), or manually type the customer's issue.
- **Local Speech-to-Text**: Uses OpenAI's **Whisper** (`tiny` model) optimized for CPU to transcribe calls securely and locally.
- **Smart Knowledge Base Retrieval (RAG)**: Built with **FAISS** and `sentence-transformers` (`all-MiniLM-L6-v2`) to retrieve the top internal solutions based on semantic similarity to the customer's issue.
- **Agent Assistance with Gemini LLM**: Uses **LangChain** and **Google Gemini** (`gemini-2.0-flash` or customizable) to summarize the best solution, present step-by-step fixes, and suggest exactly what the agent should say in Egyptian Arabic.
- **Conversation History**: Keeps track of recent turns between the customer's issue and the AI's suggestions for context awareness.

## 🏗️ Architecture
1. **UI**: Streamlit (`app.py`)
2. **Orchestrator**: Custom Pipeline (`main.py`)
3. **STT**: Whisper wrapper (`stt/whisper_stt.py`)
4. **Vector Store**: FAISS + Sentence Transformers (`rag/vector_store.py`)
5. **LLM Integration**: LangChain + Google Gemini (`llm/gemini_llm.py`)

## ⚙️ Prerequisites

- **Python 3.8+**
- **FFmpeg**: Required by Whisper for audio processing. 
  - *Windows*: Download from gyan.dev or install via Scoop (`scoop install ffmpeg`) or Winget (`winget install ffmpeg`). Ensure the `bin` folder is added to your system's `PATH`.
- **Google Gemini API Key**: Get one from Google AI Studio.

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/CUBeis/Ai-Call-Assistant-.git
   cd ai_call_assistant
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install the dependencies:**
   *(Assuming you have a `requirements.txt`. If not, install the primary packages manually)*
   ```bash
   pip install streamlit openai-whisper faiss-cpu sentence-transformers langchain langchain-google-genai langchain-core tomli
   ```

4. **Configure Secrets:**
   Create a `.streamlit/secrets.toml` file in the project root to securely store your API keys (this file is ignored by git):
   ```toml
   GEMINI_API_KEY = "your-google-gemini-api-key-here"
   GEMINI_MODEL = "gemini-2.0-flash"
   ```
   *Alternatively, you can set `GOOGLE_API_KEY` in your environment variables.*

5. **Set up the Knowledge Base:**
   Create the file `data/knowledge_base.json`. The system will automatically build the FAISS index upon startup based on this structure:
   ```json
   [
     {
       "problem": "The internet is very slow since yesterday",
       "category": "Technical Support",
       "steps": ["Check router lights", "Restart router", "Check landline cable"],
       "agent_response": "يا فندم ممكن نستأذنك نرستر الراوتر ونجرب تاني؟",
       "solution": "Customer restarted the router and the speed returned to normal."
     }
   ]
   ```

## 💻 Running the App

Start the Streamlit interface by running:
```bash
streamlit run app.py
```
Navigate to the URL provided in the terminal (usually `http://localhost:8501`) to start using your assistant!

## 📝 Logging
The app generates detailed logs in the `logs/assistant.log` file, keeping track of incoming issues, STT confidence, RAG retrieval scores, and any errors.

## 🛡️ License
This project is licensed under the MIT License.