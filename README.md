# Agentic-Refund-Case-Study
Agentic-Refund-Case-Study
## How to run:
### Commads:<br>
pip install requirements.txt <br>
set "LAB_BASE_URL=your_llm_api"<br>
set "LAB_API_KEY=your_api_key"<br>

curl.exe -i --connect-timeout 10 "%LAB_BASE_URL%/models" -H "X-API-Key: %LAB_API_KEY%"<br>
set "LAB_MODEL=your_model_id"<br>
set "NO_PROXY=your_llm_api" (if proxy fails)<br>

python run_lab.py --case known --designs workflow --runs 1<br>
