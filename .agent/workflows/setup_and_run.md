---
description: Setup and run the Agentic PDF Query Answering System
---

1. Install Python dependencies
// turbo
```powershell
pip install -r requirements.txt
```

2. Ingest Data (Ensure ./data has PDFs)
```powershell
python src/cli.py ingest --dir ./data
```

3. Query the System
```powershell
python src/cli.py query "What is the main topic of the documents?"
```
