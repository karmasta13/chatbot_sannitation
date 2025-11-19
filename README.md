# 🚰 Yaounde Sanitation AI Dashboard

A modern, interactive dashboard for analyzing sanitation service delivery data from Yaounde, Cameroon. Powered by the synthetic dataset and  Google Gemini AI for natural language queries and automated insights.




## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ai_sanitation.git
   cd ai_sanitation
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up API key** (see [Configuration](#configuration))

##  Quick Start

1. **Configure your Gemini API key** (see [Configuration](#configuration))

2. **Run the Streamlit app**
   ```bash
   streamlit run streamlit_app.py
   ```

3. **Open your browser** to `http://localhost:8501`

4. **Enter your API key** in the sidebar to enable AI features

## ⚙️ Configuration

### Google Gemini API Key

You need a Google Gemini API key to use the AI features (Chatbot and Reports). Get a free key from [Google AI Studio](https://aistudio.google.com/app/apikey).

#### Option 1: Using Streamlit Secrets (Recommended)

1. Create `.streamlit/secrets.toml`:
   ```bash
   mkdir -p .streamlit
   cp secrets.toml.template .streamlit/secrets.toml
   ```

2. Edit `.streamlit/secrets.toml` and add your API key:
   ```toml
   [general]
   GOOGLE_API_KEY = "your-actual-api-key-here"
   ```

#### Option 2: Enter in App

You can also enter the API key directly in the app's sidebar. It will be stored in session state (not persisted).


## 📁 Project Structure

```
ai_sanitation/
│
├── data/
│   └── sanitation_data.csv          # AUDC dataset
│
├── examples/
│   ├── ai_chatbot.py                 # Standalone chatbot example
│   └── secure_key_example.py         # Secure API key usage example
│
├── .streamlit/
│   ├── config.toml                   # Streamlit configuration
│   └── secrets.toml                  # API keys (not in git)
│
├── streamlit_app.py                  # Main dashboard application
├── requirements.txt                  # Python dependencies
├── secrets.toml.template            # Template for secrets.toml
├── .gitignore                        # Git ignore rules
├── LICENSE                           # License file
└── README.md                         # This file
```



1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request


