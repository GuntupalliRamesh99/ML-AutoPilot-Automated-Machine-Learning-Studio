# ML AutoPilot — Colorful Dashboard

This updated version applies a colorful purple/blue gradient theme to the supplied ML automation app:
- Gradient hero banner and dark workflow sidebar
- Colorful metric cards and action buttons
- Refined tabs, upload area, panels, spacing and typography

## Run on Windows
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```
