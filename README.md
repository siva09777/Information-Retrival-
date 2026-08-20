# TF-IDF Based Mobile Phone Information Retrieval System

A complete college-level Information Retrieval and Recommendation System built in Python from scratch using **TF-IDF (Term Frequency - Inverse Document Frequency)** and **Cosine Similarity**.

---

## Project Description

This project implements a simple **Mobile Phone Search and Recommendation Engine**. The system reads a collection of mobile phone dataset files, preprocesses the textual descriptions, converts documents and search queries into TF-IDF vector representations, and ranks the mobile phones based on their mathematical relevance to a natural language user query.

---

## Technologies

- **Python 3.x**
- **TF-IDF Vectorization**
- **Cosine Similarity**
- **File Handling & Parsing**

---

## Libraries Used

This project relies exclusively on the **Python Standard Library**:

- `os` — File path operations and reading directory contents.
- `math` — Logarithmic calculations (`math.log`) and square roots (`math.sqrt`).
- `collections` — Term counting via `Counter`.

> [!NOTE]
> **No external dependencies** (e.g., `sklearn`, `numpy`, `pandas`, `scipy`, `nltk`, or vector databases) are used. Everything is built from first principles.

---

## Architecture & Algorithm Flow

```text
Mobile Documents (.txt)
          ↓
  Text Preprocessing (Lowercase & Tokenization)
          ↓
  Term Frequency (TF)
          ↓
  Inverse Document Frequency (IDF - Smoothed)
          ↓
  TF-IDF Score Calculation
          ↓
  Mobile Phone TF-IDF Vectors
```

### Query Processing Flow

```text
      User Search Query
             ↓
    Text Preprocessing
             ↓
     Query TF & TF-IDF
             ↓
       Query Vector
             ↓
  Cosine Similarity Comparison
             ↓
  Ranked Mobile Recommendations
```

---

## Mathematical Equations

### 1. Term Frequency (TF)

$$\text{TF}(t, d) = \frac{\text{Count of term } t \text{ in document } d}{\text{Total terms in document } d}$$

### 2. Smoothed Inverse Document Frequency (IDF)

$$\text{IDF}(t) = \ln\left(\frac{N + 1}{\text{DF}(t) + 1}\right) + 1$$

Where:
- $N$ = Total number of mobile phone documents in the corpus.
- $\text{DF}(t)$ = Number of documents containing the term $t$.

### 3. TF-IDF

$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$

### 4. Cosine Similarity

$$\text{Cosine Similarity}(\vec{A}, \vec{B}) = \frac{\vec{A} \cdot \vec{B}}{\|\vec{A}\| \times \|\vec{B}\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \times \sqrt{\sum_{i=1}^{n} B_i^2}}$$

---

## Project Structure

```text
TF_IDF_Mobile_IR/
│
├── mobiles/
│   ├── Mobile1.txt    (Samsung Galaxy S25 Ultra)
│   ├── Mobile2.txt    (iPhone 16 Pro Max)
│   ├── Mobile3.txt    (ASUS ROG Phone 9)
│   ├── Mobile4.txt    (Google Pixel 9 Pro)
│   ├── Mobile5.txt    (OnePlus 13)
│   ├── Mobile6.txt    (Nothing Phone (3))
│   ├── Mobile7.txt    (Xiaomi 15 Ultra)
│   ├── Mobile8.txt    (Vivo X200 Pro)
│   ├── Mobile9.txt    (Motorola Edge 50 Pro)
│   └── Mobile10.txt   (Redmi Note 14 Pro+)
│
├── main.py
├── README.md
└── requirements.txt
```

---

## How to Run

1. Open your terminal or Command Prompt (CMD).
2. Navigate to the project directory:

```cmd
cd TF_IDF_Mobile_IR
```

3. Run the application:

```cmd
python main.py
```

---

## Example Queries

Try entering any of the following 5–6 word search queries when prompted:

1. **Gaming focus**:
   ```text
   gaming phone powerful processor
   ```
2. **Camera focus**:
   ```text
   best camera phone photography
   ```
3. **Battery and screen**:
   ```text
   long battery premium display
   ```
4. **Budget performance**:
   ```text
   affordable phone good performance
   ```
5. **Charging and storage**:
   ```text
   fast charging large storage
   ```
6. **Handling unknown terms**:
   ```text
   futuristic foldable phone camera
   ```
