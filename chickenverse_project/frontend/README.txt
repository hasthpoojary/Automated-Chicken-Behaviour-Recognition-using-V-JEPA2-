ChickenAct Streamlit dashboard

1) Put app.py and requirements.txt in your project folder (e.g. D:\chickenverse_project\frontend).
2) In PowerShell:
   cd D:\chickenverse_project\frontend
   ..\venv\Scripts\python.exe -m pip install -r requirements.txt
   ..\venv\Scripts\python.exe -m streamlit run app.py

The Overview/Evaluation pages display the five-seed results available from the experiment.
Video prediction calls a project inference script as:
   python predict_video.py <video-file-path>
That script must use the same feature extraction + classifier and print the predicted class. This dashboard does not fabricate a prediction when the inference script is missing or errors.
