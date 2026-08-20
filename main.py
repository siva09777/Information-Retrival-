import os
import sys
import math
from collections import Counter


def read_documents(folder_path):
    """
    Reads all .txt files from the specified folder.
    Returns a dictionary mapping filename to raw text.
    """
    if not os.path.exists(folder_path):
        print(f"Error: Directory '{folder_path}' does not exist.")
        return {}

    documents = {}
    filenames = sorted(os.listdir(folder_path))
    for fname in filenames:
        if fname.endswith(".txt"):
            fpath = os.path.join(folder_path, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
                    if content.strip():
                        documents[fname] = content
                    else:
                        print(f"Warning: Document '{fname}' is empty and will be skipped.")
            except Exception as e:
                print(f"Error reading file '{fname}': {e}")

    return documents


def preprocess(text):
    """
    Preprocesses text:
    1. Converts text to lowercase.
    2. Removes non-alphanumeric characters (replacing with spaces).
    3. Tokenizes using split().
    """
    if not text:
        return []
    
    cleaned_chars = []
    for char in text.lower():
        if char.isalnum() or char.isspace():
            cleaned_chars.append(char)
        else:
            cleaned_chars.append(" ")
            
    cleaned_text = "".join(cleaned_chars)
    tokens = cleaned_text.split()
    return tokens


def calculate_tf(tokens):
    """
    Calculates Term Frequency (TF):
    TF(term) = Number of occurrences of term / Total number of terms
    """
    if not tokens:
        return {}
    
    total_words = len(tokens)
    counts = Counter(tokens)
    tf = {}
    for word, count in counts.items():
        tf[word] = count / total_words
    return tf


def calculate_idf(all_documents):
    """
    Calculates Smoothed Inverse Document Frequency (IDF):
    IDF = log((N + 1) / (DF + 1)) + 1
    N = Total number of mobile phone documents
    DF = Number of documents containing the word
    """
    N = len(all_documents)
    if N == 0:
        return {}

    # Find Document Frequency (DF) for each word
    df = Counter()
    for tokens in all_documents:
        unique_tokens = set(tokens)
        for token in unique_tokens:
            df[token] += 1

    idf = {}
    for word, document_freq in df.items():
        idf[word] = math.log((N + 1.0) / (document_freq + 1.0)) + 1.0

    return idf


def calculate_tfidf(tf, idf):
    """
    Calculates TF-IDF = TF * IDF for each word in a document.
    """
    tfidf = {}
    for word, tf_val in tf.items():
        idf_val = idf.get(word, 0.0)
        tfidf[word] = tf_val * idf_val
    return tfidf


def create_vocabulary(idf):
    """
    Creates a sorted unique list of all words in the corpus vocabulary.
    """
    return sorted(list(idf.keys()))


def create_vector(tfidf, vocabulary):
    """
    Converts a TF-IDF dictionary into a numerical vector matching the vocabulary ordering.
    Missing words receive a value of 0.
    """
    return [tfidf.get(word, 0.0) for word in vocabulary]


def cosine_similarity(vector1, vector2):
    """
    Calculates Cosine Similarity manually:
    Cosine = (A · B) / (|A| * |B|)
    Handles zero vectors safely without division by zero errors.
    """
    if not vector1 or not vector2 or len(vector1) != len(vector2):
        return 0.0

    dot_product = sum(v1 * v2 for v1, v2 in zip(vector1, vector2))
    magnitude1 = math.sqrt(sum(v1 ** 2 for v1 in vector1))
    magnitude2 = math.sqrt(sum(v2 ** 2 for v2 in vector2))

    if magnitude1 == 0.0 or magnitude2 == 0.0:
        return 0.0

    return dot_product / (magnitude1 * magnitude2)


def extract_mobile_details(file_path):
    """
    Helper function to parse key information from a mobile phone document file.
    """
    details = {}
    if not os.path.exists(file_path):
        return details

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line and not line.startswith("Description:"):
                    key, val = line.split(":", 1)
                    details[key.strip()] = val.strip()
    except Exception as e:
        print(f"Error reading mobile details from {file_path}: {e}")

    return details


def main():
    # Force UTF-8 output encoding if possible to avoid CP1252 console issues on Windows
    if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    print("=" * 60)
    print("        TF-IDF MOBILE PHONE INFORMATION RETRIEVAL")
    print("=" * 60)

    # Resolve mobiles directory path
    base_dir = os.path.dirname(os.path.abspath(__file__))
    folder_path = os.path.join(base_dir, "mobiles")

    if not os.path.exists(folder_path):
        # Fallback to local 'mobiles' directory relative to CWD
        folder_path = "mobiles"

    # Step 1: Read all documents
    raw_docs = read_documents(folder_path)
    if not raw_docs:
        print("Error: No mobile phone documents found. Exiting application.")
        return

    doc_filenames = list(raw_docs.keys())
    print(f"\nMobile phones loaded: {len(doc_filenames)}")

    # Step 2: Preprocess documents
    processed_docs = {fname: preprocess(raw_docs[fname]) for fname in doc_filenames}

    # Step 3: Calculate TF for each document
    tf_docs = {fname: calculate_tf(processed_docs[fname]) for fname in doc_filenames}

    # Step 4: Calculate IDF across the collection
    doc_token_lists = list(processed_docs.values())
    idf_dict = calculate_idf(doc_token_lists)

    # Step 5: Calculate TF-IDF for each document
    tfidf_docs = {fname: calculate_tfidf(tf_docs[fname], idf_dict) for fname in doc_filenames}

    # Step 6: Create Common Vocabulary
    vocabulary = create_vocabulary(idf_dict)
    print(f"Vocabulary size: {len(vocabulary)}")

    if not vocabulary:
        print("Error: Vocabulary is empty. Exiting application.")
        return

    # Step 7: Create Document Vectors
    doc_vectors = {fname: create_vector(tfidf_docs[fname], vocabulary) for fname in doc_filenames}

    print("\n" + "=" * 60)
    print("MOBILE PHONE SEARCH")
    print("=" * 60)
    print("\nEnter a search query of 5-6 words.")
    print("\nExamples:")
    print(" - gaming phone powerful processor")
    print(" - best camera phone photography")
    print(" - long battery premium display")
    print(" - affordable phone good performance")
    print(" - fast charging large storage")

    if len(sys.argv) > 1:
        user_query = " ".join(sys.argv[1:]).strip()
        print(f"\nQuery: {user_query}")
    else:
        try:
            user_query = input("\nQuery: ").strip()
        except (EOFError, KeyboardInterrupt):
            user_query = "gaming phone powerful processor"
            print(f"\n[Default Query]: {user_query}")

    if not user_query:
        print("Warning: Query is empty. Displaying zero similarity results.")

    # Step 8: Preprocess Query
    query_tokens = preprocess(user_query)

    # Step 9: Handle Unknown Query Words
    unknown_words = [token for token in query_tokens if token not in idf_dict]
    if unknown_words:
        print(f"\nNote: Some query words were not found in the mobile database ({', '.join(unknown_words)}).")
        print("They will be ignored.")

    # Step 10: Calculate Query TF, TF-IDF, Vector
    query_tf = calculate_tf(query_tokens)
    query_tfidf = calculate_tfidf(query_tf, idf_dict)
    query_vector = create_vector(query_tfidf, vocabulary)

    # Step 11: Calculate Cosine Similarity with all documents
    results = []
    for fname in doc_filenames:
        score = cosine_similarity(query_vector, doc_vectors[fname])
        results.append((fname, score))

    # Step 12: Rank mobile phones (Highest to Lowest)
    results.sort(key=lambda item: item[1], reverse=True)

    print("\n" + "=" * 60)
    print("MOBILE PHONE RANKING")
    print("=" * 60 + "\n")

    for fname, score in results:
        print(f"{fname} -> Score: {score:.2f}")

    # Step 13: Display Top 3 Recommendations
    print("\n" + "=" * 60)
    print("TOP 3 MOST RELEVANT MOBILE PHONES")
    print("=" * 60 + "\n")

    top_3 = results[:3]
    for idx, (fname, score) in enumerate(top_3, 1):
        print(f"{idx}. {fname} -> Score: {score:.2f}")

    # Step 14: Display Details of Top 3 Recommended Mobile Phones
    print("\n" + "=" * 60)
    print("TOP 3 MOBILE PHONE DETAILS")
    print("=" * 60 + "\n")

    for idx, (fname, score) in enumerate(top_3, 1):
        fpath = os.path.join(folder_path, fname)
        details = extract_mobile_details(fpath)

        name = details.get("Name", fname)
        brand = details.get("Brand", "N/A")
        category = details.get("Category", "N/A")
        processor = details.get("Processor", "N/A")
        ram = details.get("RAM", "N/A")
        storage = details.get("Storage", "N/A")
        display = details.get("Display", "N/A")
        refresh = details.get("Refresh Rate", "N/A")
        camera = details.get("Camera", "N/A")
        battery = details.get("Battery", "N/A")
        charging = details.get("Charging", "N/A")

        print(f"{idx}. {name}")
        print(f"   Brand: {brand}")
        print(f"   Category: {category}")
        print(f"   Processor: {processor}")
        print(f"   RAM: {ram}")
        print(f"   Storage: {storage}")
        print(f"   Display: {display}")
        if refresh != "N/A":
            print(f"   Refresh Rate: {refresh}")
        print(f"   Camera: {camera}")
        print(f"   Battery: {battery}")
        if charging != "N/A":
            print(f"   Charging: {charging}")
        print(f"   Relevance Score: {score:.2f}\n")


if __name__ == "__main__":
    main()
