ChickenAct AI — Local Web Dashboard
===================================

This is a working local web interface for your existing ChickenAct model.
It uploads a video to a local Flask backend, uses your cached V-JEPA 2 model
and behavior_head.pt, then displays the top five model scores as bars and a chart.

SETUP (Windows PowerShell)
--------------------------

1. Copy app.py and the templates folder into:
   D:\chickenverse_project

2. Copy your existing trained classifier:
   behavior_head.pt
   into D:\chickenverse_project if it is not already there.
   Do NOT replace your trained file.

3. Open PowerShell in D:\chickenverse_project and activate your existing venv:
   .\venv\Scripts\Activate.ps1

4. Install Flask (only if it is not installed):
   python -m pip install flask

   Your existing project should already have torch, torchvision, transformers,
   opencv-python, numpy and the other model dependencies installed. If any are
   missing, install them into the same venv. Avoid reinstalling torch unless needed.

5. Keep Hugging Face offline mode enabled (works with your cached model):
   $env:HF_HUB_OFFLINE="1"

6. Start the dashboard:
   python .\app.py

7. Wait for the model to load. Then open this address in your browser:
   http://127.0.0.1:5000

8. Select a video from any folder and click "Analyze behavior".
   The page shows the actual model prediction, top five scores, bars and chart.

IMPORTANT
---------
- Keep the PowerShell window running while using the website.
- Use Ctrl+C in that window to stop the server.
- This dashboard is local to your computer; it is not published on the internet.
- The first launch loads the 1.3 GB model into memory and may take a little time.
- CUDA is used if torch.cuda.is_available() is true; otherwise CPU is used.
- Upload limit is 500 MB.
- Model scores are softmax outputs, not calibrated probabilities.
- Your pilot test accuracy was 50.4% on 135 test clips. Clearly describe this as
  a research prototype and do not claim it is highly accurate yet.
- The classifier always chooses one of its 15 trained behavior classes. It does
  not currently detect "unknown / not a chicken".
- The backend loads behavior_head.pt from the same folder as app.py and uses the
  cached repository facebook/vjepa2-vitl-fpc64-256 with local_files_only=True.
