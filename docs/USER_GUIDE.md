# User Guide — RoadSense AI

## 1. Starting the Application (Windows PowerShell)

### Start the Backend API
```powershell
& "C:\venvs\roadsense-ai\Scripts\Activate.ps1"
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

### Start the Frontend Web App (in a second terminal)
```powershell
cd frontend
npm run dev
```
Open `http://localhost:5173` in your browser.

## 2. Running an Image Inspection
1. Choose **New inspection** on the dashboard or **Inspect** in the navigation.
2. Upload a road photo (JPEG, PNG, WebP, BMP; max 20 MB).
3. Open **Detection settings** to change confidence, IoU, or road importance.
4. Click **Run Damage Detection**.
5. Review the annotated image, per-class defect counts, bounding-box table, and the decision-support priority label.
6. Optionally enter a **Location Name** / **Notes** (EXIF GPS is extracted automatically if present in the photo) and click **Save Inspection Report**.

## 3. Reviewing History & Analytics
- **History:** Filter saved inspections by priority, open full side-by-side reports, update review status (`completed` / `reviewed` / `archived`), or delete records.
- **Dashboard & Analytics:** The dashboard shows recent inspections and priorities. Open **More → Analytics** for inspection trends or switch to **Research dataset** for experiment charts. On phones, use the navigation menu.
- **Settings:** Save your preferred default confidence threshold, IoU threshold, and road importance.
