# LinkedIn Growth & Management Toolkit 🚀

A collection of Python scripts to analyze, optimize, and grow your LinkedIn presence.

## 📁 Project Structure

| File | Purpose |
|------|---------|
| `config.py` | Centralized configuration (API keys, LinkedIn credentials, settings) |
| `profile_analyzer.py` | Analyzes your LinkedIn profile & posts, gives improvement suggestions |
| `job_contact_scraper.py` | Scrapes jobs & contacts from relevant companies |
| `company_shortlister.py` | Connects to Apify to shortlist target companies |
| `post_humanizer.py` | Suggests, humanizes & improves your LinkedIn posts |
| `post_analytics.py` | Analyzes your post performance — what works & what doesn't |

## 🛠️ Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API keys:**
   - Copy `config.py` and fill in your API keys:
     - OpenAI API key (for post humanization & suggestions)
     - Apify API token (for company shortlisting & scraping)
     - LinkedIn credentials (for profile analysis)

3. **Run any module:**
   ```bash
   python profile_analyzer.py
   python job_contact_scraper.py
   python company_shortlister.py
   python post_humanizer.py
   python post_analytics.py
   ```

## 📌 Notes
- Never commit your `config.py` with real API keys. Use environment variables or a `.env` file.
- LinkedIn scraping should comply with LinkedIn's Terms of Service.
- Apify actors may require a paid plan depending on usage.
