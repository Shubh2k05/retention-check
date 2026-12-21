# Student Retention Check (Group H)

A Python web app that estimates a student's chance of dropping out.

- `train.py` loads the data, makes the charts, trains Logistic Regression, Decision Tree and Random Forest, compares them, and saves the best model.
- `app.py` is the Flask website. It loads the saved model and predicts for one student (guided questions) or a whole uploaded CSV.

## 1. Add the dataset
Put `students.csv` (downloaded from the notebook, Step 27) into the `data/` folder.
If the file is missing, `train.py` tries to download the dataset from the UCI repository itself.

## 2. Run it on your computer
```
pip install -r requirements.txt
python train.py
python app.py
```
Open http://localhost:5000

## 3. Put it online (free, on Render)
1. Create a free account at github.com. Make a **new public repository** and upload everything in this folder (including `data/students.csv`).
2. Create a free account at render.com and choose **New, Web Service**. Connect your GitHub repository.
3. Use these settings:
   - Language: **Python 3**
   - Build Command: `pip install -r requirements.txt && python train.py`
   - Start Command: `gunicorn app:app`
   - Instance type: **Free**
4. Click **Create Web Service**. After a few minutes you get a link like `https://your-name.onrender.com`.

Note: on the free plan the site goes to sleep when nobody uses it, so the first visit after a quiet period can take about a minute to load.
