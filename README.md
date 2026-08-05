python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m tests.test_smoke        # 21 checks, no dataset needed 
python scripts/get_data.py        # ~4 GB from Kaggle (If using API)
python scripts/get_data.py --verify   # confirm what landed on disk


python -m src.train --max-per-class 5000 --epochs 3 # Test run

python -m src.evaluate --split test
python app.py                     # http://127.0.0.1:7860
