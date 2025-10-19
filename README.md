# Snaphomz Trial – Sai Vinjamuri

## 🛠 Setup

**Python version:** 3.12
**OS:** Windows 11 / CPU only

### Environment setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**(Optional)** If FAISS doesn’t install automatically:

```bash
pip install faiss-cpu==1.8.0
```

---

## ▶️ How to Run


### – Jupyter Notebook

1. Open `notebooks/trial.ipynb` in VS Code.
2. Select the kernel `.venv\Scripts\python.exe`.
3. **Run All Cells** to execute all phases:

   * **Task 1:** Data Cleaning
   * **Task 2:** EDA Visualizations
   * **Task 3:** Model Training
   * **Task 4:** RAG Q&A Feature


---

## 💡 Decisions

### Target & Features

* **Target:** `price_per_sqft` (continuous regression)
* **Features:** `beds`, `baths`, `sqft`, `city` (one-hot encoded)
* **Derived Field:** `price_per_sqft = price / sqft`

### Train/Test Split & Metrics

* **Split:** 80/20 (random_state = 42)
* **Metrics:**

  * MAE: **114.94**
  * RMSE: **156.16**
  * R²: **0.554**
* **Model:** Linear Regression (Baseline)

### Retrieval & LLM Approach

* **LLM Feature:** RAG mini Q&A over listing remarks
* **Embedding Model:** `all-MiniLM-L6-v2` (SentenceTransformers)
* **Vector Index:** FAISS `IndexFlatIP` (cosine similarity)
* **Answer Logic:** Retrieve top-k snippets → simple rule-based answer
* **Example Query:** *"Does this listing mention a pool?"*

  * **Answer:** *"Yes, at least one retrieved remark mentions a pool."*

### Assumptions & Trade-offs

* 100% open-source; no paid APIs used.
* Local CPU inference (no GPU required).
* `remarks` treated as unstructured text data.
* Linear Regression chosen for simplicity; non-linear models possible later.
* Q&A grounded only on retrieved snippets to avoid hallucination.

---

## 📊 Results Summary

| Phase             | Highlight                                                                          |
| :---------------- | :--------------------------------------------------------------------------------- |
| **Data Cleaning** | Standardized columns, filled nulls, computed `price_per_sqft`.                     |
| **EDA**           | Identified city-wise price variations and ~0.8 correlation between sqft and price. |
| **Model**         | R² = 0.55 baseline; sqft & city strongest predictors.                              |
| **LLM Feature**   | RAG Q&A retrieves factual remarks like *"pool"*, *"garage"*, *"renovation"*.       |

---

## ⚠️ Known Limitations

* Small dataset; limited generalization.
* Linear model underfits high-end outliers.
* Rule-based Q&A can be enhanced with small LLM text generation.
* CPU-only environment slows embedding generation.

---