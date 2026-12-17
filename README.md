# Agentic-Refund-Case-Study
Agentic-Refund-Case-Study
## How to run:
Commads:
set "LAB_BASE_URL=your_llm_api"
set "LAB_API_KEY=your_api_key"

curl.exe -i --connect-timeout 10 "%LAB_BASE_URL%/models" -H "X-API-Key: %LAB_API_KEY%"
set "LAB_MODEL=your_model_id"
set "NO_PROXY=your_llm_api" (if proxy fails)

python run_lab.py --case known --designs workflow --runs 1
