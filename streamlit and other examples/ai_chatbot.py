import pandas as pd
import matplotlib.pyplot as plt
import google.generativeai as genai
import json

class AISewerChatbot:
    def __init__(self, csv_file, api_key):
        """Initialize chatbot with data and AI"""
        # Load data
        self.df = pd.read_csv(csv_file)
        print(f"✅ Loaded {len(self.df)} rows")
        
        # Setup AI - TRY MULTIPLE MODELS
        genai.configure(api_key=api_key)
        
        # Try to find a working model
        self.model = self._initialize_model()
        
        if not self.model:
            raise Exception("Could not initialize any Gemini model. Check your API key.")
        
        print("✅ AI initialized")
        
        # Create data schema for AI to understand
        self.schema = {
            'columns': list(self.df.columns),
            'date_range': f"{self.df['date'].min()} to {self.df['date'].max()}",
            'sample': self.df.head(2).to_dict('records')
        }
    
    def _initialize_model(self):
        """Try different model names to find one that works"""
        model_names = [
            'models/gemini-2.5-flash',      # Newest, fastest
            'models/gemini-2.0-flash',      # Very stable
            'models/gemini-flash-latest',   # Always latest flash
            'models/gemini-2.5-pro',        # Most powerful
            'models/gemini-pro-latest'      # Always latest pro
        ]
        
        for model_name in model_names:
            try:
                print(f"🔄 Trying model: {model_name}")
                model = genai.GenerativeModel(model_name)
                # Test it works
                test_response = model.generate_content("Hello")
                print(f"✅ Successfully using: {model_name}")
                return model
            except Exception as e:
                print(f"❌ {model_name} failed: {str(e)[:80]}")
                continue
        
        return None
    
    def ask(self, user_question):
        """Main function - ask a question and get answer"""
        print(f"\n{'='*60}")
        print(f"❓ YOU: {user_question}")
        print('='*60)
        
        try:
            # Step 1: Use AI to understand the question
            intent = self._parse_question(user_question)
            
            if not intent:
                return "Sorry, I couldn't understand that. Can you rephrase?"
            
            # Step 2: Execute the query
            result = self._execute_query(intent)
            
            # Step 3: Generate answer
            answer = self._generate_answer(result, intent)
            
            print(f"\n🤖 BOT: {answer}")
            
            # Step 4: Create visualization if applicable
            self._visualize(result, intent)
            
            return answer
            
        except Exception as e:
            error_msg = f"Error processing question: {str(e)}"
            print(f"\n❌ {error_msg}")
            return error_msg
    
    def _parse_question(self, question):
        """Use AI to understand what user wants"""
        
        prompt = f"""You are analyzing sanitation data for Yaounde, Cameroon.

DATABASE SCHEMA:
- Columns: {', '.join(self.schema['columns'])}
- Date range: {self.schema['date_range']}

COLUMN MEANINGS:
- complaints: Number of service complaints received
- resolved: Complaints that were resolved
- blocks: Number of sewer blockages
- sewer_revenue: Revenue in CFA Francs
- opex: Operating expenses in CFA Francs
- san_staff: Sanitation staff count
- w_staff: Water staff count
- propoor_popn: Population served by pro-poor programs
- sewer_length: Length of sewer network (km)
- sewer_billed: Amount billed for sewer services

USER QUESTION: "{question}"

TASK: Parse this question into a structured query.

Return ONLY valid JSON with no markdown formatting:
{{
    "action": "sum|mean|max|min|trend|compare",
    "metric": "column_name",
    "time_filter": "YYYY or Mon YYYY or null",
    "confidence": 0.0-1.0
}}

EXAMPLES:
- "How many complaints in 2024?" → {{"action": "sum", "metric": "complaints", "time_filter": "2024", "confidence": 0.95}}
- "Average revenue?" → {{"action": "mean", "metric": "sewer_revenue", "time_filter": null, "confidence": 0.9}}
- "Show complaints trend" → {{"action": "trend", "metric": "complaints", "time_filter": null, "confidence": 0.95}}

Return ONLY the JSON object, no other text:"""

        try:
            # Call AI
            response = self.model.generate_content(prompt)
            text = response.text.strip()
            
            # Clean response - remove markdown if present
            if '```json' in text:
                text = text.split('```json')[1].split('```')[0]
            elif '```' in text:
                text = text.split('```')[1].split('```')[0]
            
            text = text.strip()
            
            # Parse JSON
            intent = json.loads(text)
            
            print(f"🧠 AI understood: {intent['action']} on {intent['metric']}")
            print(f"   Confidence: {intent['confidence']:.0%}")
            
            return intent
            
        except json.JSONDecodeError as e:
            print(f"❌ JSON Parse Error: {e}")
            print(f"AI Response was: {text if 'text' in locals() else 'No response'}")
            return None
        except Exception as e:
            print(f"❌ AI Error: {e}")
            return None
    
    def _execute_query(self, intent):
        """Execute the query on actual data"""
        
        # Filter by time if specified
        df_filtered = self.df.copy()
        if intent['time_filter']:
            df_filtered = df_filtered[df_filtered['date'].str.contains(intent['time_filter'])]
            
            if len(df_filtered) == 0:
                return {'error': f"No data found for {intent['time_filter']}"}
        
        metric = intent['metric']
        action = intent['action']
        
        # Execute based on action
        if action == 'sum':
            value = df_filtered[metric].sum()
            return {
                'type': 'single_value',
                'value': value,
                'metric': metric,
                'time_filter': intent['time_filter']
            }
            
        elif action == 'mean':
            value = df_filtered[metric].mean()
            return {
                'type': 'single_value',
                'value': value,
                'metric': metric,
                'time_filter': intent['time_filter']
            }
            
        elif action == 'max':
            max_row = df_filtered.loc[df_filtered[metric].idxmax()]
            return {
                'type': 'max_value',
                'value': max_row[metric],
                'date': max_row['date'],
                'metric': metric
            }
            
        elif action == 'min':
            min_row = df_filtered.loc[df_filtered[metric].idxmin()]
            return {
                'type': 'min_value',
                'value': min_row[metric],
                'date': min_row['date'],
                'metric': metric
            }
            
        elif action == 'trend':
            return {
                'type': 'trend',
                'data': df_filtered[['date', metric]],
                'metric': metric
            }
        
        else:
            return {'error': 'Unknown action'}
    
    def _generate_answer(self, result, intent):
        """Convert result to natural language"""
        
        if 'error' in result:
            return result['error']
        
        metric_name = result['metric'].replace('_', ' ').title()
        
        if result['type'] == 'single_value':
            value = result['value']
            time_msg = f" in {result['time_filter']}" if result['time_filter'] else ""
            
            if intent['action'] == 'sum':
                return f"Total {metric_name}{time_msg}: {value:,.0f}"
            elif intent['action'] == 'mean':
                return f"Average {metric_name}{time_msg}: {value:,.2f}"
                
        elif result['type'] == 'max_value':
            return f"Highest {metric_name}: {result['value']:,.0f} in {result['date']}"
            
        elif result['type'] == 'min_value':
            return f"Lowest {metric_name}: {result['value']:,.0f} in {result['date']}"
            
        elif result['type'] == 'trend':
            return f"Showing {metric_name} trend over time"
        
        return "Result generated"
    
    def _visualize(self, result, intent):
        """Create chart if applicable"""
        
        if result.get('type') == 'trend':
            data = result['data']
            metric = result['metric']
            
            plt.figure(figsize=(14, 6))
            plt.plot(data['date'], data[metric], marker='o', linewidth=2, markersize=6, color='#1f77b4')
            
            # Add average line
            avg = data[metric].mean()
            plt.axhline(y=avg, color='red', linestyle='--', alpha=0.7, 
                       label=f'Average: {avg:,.0f}')
            
            plt.xticks(rotation=45, ha='right')
            plt.xlabel('Date', fontsize=12, fontweight='bold')
            plt.ylabel(metric.replace('_', ' ').title(), fontsize=12, fontweight='bold')
            plt.title(f'{metric.replace("_", " ").title()} Trend Analysis', 
                     fontsize=14, fontweight='bold')
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

# ============================================
# TEST THE CHATBOT
# ============================================

if __name__ == "__main__":
    
    # Your API key - DO NOT commit real keys to git!
    # Option 1: Use environment variable
    import os
    API_KEY = os.environ.get('GOOGLE_API_KEY')
    
    # Option 2: Load from secrets (if using Streamlit secrets)
    # import streamlit as st
    # API_KEY = st.secrets.get("GOOGLE_API_KEY", None)
    
    # Option 3: Hardcode for local testing only (NOT RECOMMENDED)
    # API_KEY = "your-api-key-here"
    
    if not API_KEY:
        raise ValueError("Please set GOOGLE_API_KEY environment variable or update this script")
    
    # Create chatbot
    try:
        bot = AISewerChatbot('../data/sanitation_data.csv', API_KEY)
        
        # Test questions
        test_questions = [
            "How many complaints were there in 2024?",
            "What's the average revenue?",
            "Show me the complaints trend over time",
            "Which month had the most blockages?",
            "What was the lowest revenue month?"
        ]
        
        print("\n" + "="*60)
        print("🤖 TESTING AI SANITATION CHATBOT")
        print("="*60)
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n[Question {i}/{len(test_questions)}]")
            bot.ask(question)
            
            if i < len(test_questions):
                input("\nPress Enter for next question...")
        
        print("\n" + "="*60)
        print("✅ ALL TESTS COMPLETE!")
        print("="*60)
            
    except Exception as e:
        print(f"\n❌ FAILED TO START: {e}")
        print("\nTry running: python test_gemini.py")