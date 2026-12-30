# Running AgroPredict Pro on Windows

This guide explains how to set up and run AgroPredict Pro on a Windows computer.

## 1. Prerequisites

Before starting, make sure you have:

- Windows 10 or Windows 11.
- Python 3.12 or newer.
- Git.
- Visual Studio Code (recommended).

## 2. Clone the repository

Open PowerShell and run:

```powershell
git clone https://github.com/abdullahwasimbutt-sudo/agropredict_pro.git
cd agropredict_pro
```

## 3. Create a virtual environment

Create a virtual environment to keep project dependencies separate:

```powershell
python -m venv .venv
```

## 4. Activate the virtual environment

Run these commands in PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

You should see `(.venv)` at the beginning of your terminal prompt.

## 5. Install application dependencies

Install the packages required to run the Streamlit application:

```powershell
python -m pip install --upgrade pip
python -m pip install -r app\requirements.txt
```

## 6. Run the application

Start AgroPredict Pro with:

```powershell
python -m streamlit run app/streamlit_app.py
```

The application should open in your browser. If it does not, visit:

`http://localhost:8501`

## 7. Troubleshooting

### Python is not recognized

Make sure Python is installed and added to your Windows PATH. Restart PowerShell after installation.

### PowerShell does not allow virtual environment activation

Run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate the environment again.

### A required package is missing

Make sure your virtual environment is activated and reinstall the application dependencies:

```powershell
python -m pip install -r app\requirements.txt
```

### Port 8501 is already in use

Run Streamlit on another port:

```powershell
python -m streamlit run app/streamlit_app.py --server.port 8502
```

## 8. Stop the application

Press `Ctrl + C` in the PowerShell terminal to stop the Streamlit server.

To leave the virtual environment, run:

```powershell
deactivate
```

---

**Note:** The application uses the trained model included in the repository. You do not need to train a new model just to run the application.