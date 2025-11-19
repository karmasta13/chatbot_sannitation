# Setup Guide

This guide will help you set up the Yaounde Sanitation AI Dashboard on your local machine.

## Prerequisites

- **Python 3.8+** installed on your system
- **pip** (Python package manager)
- **Git** (for cloning the repository)
- **Google Gemini API Key** (free from [Google AI Studio](https://aistudio.google.com/app/apikey))

## Step-by-Step Setup

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/ai_sanitation.git
cd ai_sanitation
```

### 2. Create Virtual Environment

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Data

Ensure the `data/sanitation_data.csv` file is present. If not, add your dataset to the `data/` directory.

### 5. Configure API Key

#### Option A: Using Streamlit Secrets (Recommended)

1. Create the secrets file:
   ```bash
   mkdir -p .streamlit
   cp secrets.toml.template .streamlit/secrets.toml
   ```

2. Edit `.streamlit/secrets.toml`:
   ```toml
   [general]
   GOOGLE_API_KEY = "your-actual-api-key-here"
   ```

#### Option B: Environment Variable

```bash
# On macOS/Linux
export GOOGLE_API_KEY="your-actual-api-key-here"

# On Windows (PowerShell)
$env:GOOGLE_API_KEY="your-actual-api-key-here"
```

#### Option C: Enter in App

You can also enter the API key directly in the app's sidebar when you run it.

### 6. Run the Application

```bash
streamlit run streamlit_app.py
```

The app will open automatically in your browser at `http://localhost:8501`

## Troubleshooting

### Import Errors

If you encounter import errors:
```bash
pip install --upgrade -r requirements.txt
```

### Port Already in Use

If port 8501 is already in use:
```bash
streamlit run streamlit_app.py --server.port 8502
```

### API Key Issues

- Verify your API key is correct
- Check that the key has proper permissions
- Ensure the key is not expired
- Try generating a new key from [Google AI Studio](https://aistudio.google.com/app/apikey)

### Data File Not Found

Ensure `data/sanitation_data.csv` exists. The file should have columns:
- `date`
- `complaints`
- `resolved`
- `blocks`
- `sewer_revenue`
- `opex`
- `san_staff`
- `w_staff`
- `propoor_popn`

## Next Steps

- Read the [README.md](README.md) for feature overview
- Explore the `examples/` directory for additional scripts



