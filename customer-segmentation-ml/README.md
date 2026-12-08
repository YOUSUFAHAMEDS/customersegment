# Customer Segmentation using Machine Learning

An interactive Python data science project that groups customers using K-Means clustering and presents the results in a Streamlit dashboard.

## Project workflow
1. Load customer data from the included CSV or upload your own.
2. Clean missing and invalid values in the required numeric columns.
3. Standardize age, annual income and spending score.
4. Apply K-Means clustering.
5. Evaluate the clusters with the silhouette score.
6. Use PCA to visualize the clusters in two dimensions.
7. Explore customer group profiles and download the segmented data.

## Technology
- Python
- Pandas and NumPy
- Scikit-learn
- Plotly
- Streamlit

## Run locally in VS Code

Open this folder in VS Code. In the terminal, run these commands one at a time:

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

Install packages:
```bash
pip install -r requirements.txt
```

Start the dashboard:
```bash
streamlit run app.py
```

Streamlit will provide a local URL, usually `http://localhost:8501`.

## Dataset format

The included `data/customers.csv` is a synthetic learning dataset. Your CSV should include these columns:

| Column | Required |
|---|---|
| Age | Yes |
| Annual Income (k$) | Yes |
| Spending Score (1-100) | Yes |
| CustomerID | No |
| Gender | No |

Column names should match exactly. Each row should represent one customer.

## Important notes
- The included data is generated for demonstration and does not represent real customers.
- K-Means is an unsupervised learning algorithm: it finds groups from feature similarity and does not predict a pre-existing customer label.
- The K value can be changed in the sidebar. Compare silhouette scores and cluster profiles rather than assuming one K is always best.
- PCA is used for a 2D visualization; the clustering itself uses all three standardized numeric features.
