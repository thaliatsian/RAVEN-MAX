import os
#Disable HuggingFace tokenizers parallelism to avoid fork warnings in multiprocessing
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
#Reduce TensorFlow logging and set before importing TensorFlow
#Use '3' to show only errors (0=all, 1=info, 2=warning, 3=error)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np

import sys, getopt
import pickle
#import TensorFlow and set TF1 compatibility mode early
import tensorflow as tf
import subprocess
import re
from models import prodlda

import pandas as pd
from nltk.corpus import stopwords
# from datasets import load_dataset
 
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import CountVectorizer

stop_words = set(stopwords.words("english"))
_lemm = WordNetLemmatizer()

#GPU Setup 
def setup_gpu():
    """Select the GPU with the most free memory and set it for TensorFlow, enables memory growth"""
    gpus = tf.config.list_physical_devices('GPU')
    
    print("TensorFlow version:", tf.__version__)
    print("GPU available:", tf.config.list_physical_devices('GPU'))

    print(f"Detected {len(gpus)} GPU(s):")
    for i, gpu in enumerate(gpus):
        print(f"  [{i}] {gpu}")

    #Use nvidia-smi to get free memory per GPU
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,index", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True
        )
        lines = result.stdout.strip().split("\n")
        free_memories = [int(re.split(r",\s*", line)[0]) for line in lines]
        indices = [int(re.split(r",\s*", line)[1]) for line in lines]

        #Select GPU with max free memory
        max_index = indices[free_memories.index(max(free_memories))]
        selected_gpu = gpus[max_index]

        tf.config.set_visible_devices([selected_gpu], 'GPU')
        tf.config.experimental.set_memory_growth(selected_gpu, True)
        print(f"Using GPU [{max_index}] with most free memory: {selected_gpu}")

    except Exception as e:
        print(f"Could not auto-select GPU: {e}")
        print("Using all available GPUs.")
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e2:
                print(e2)

def files_exist(*paths):
    return all(os.path.exists(p) for p in paths)

def load_bow_paths():
    """Default RAVEN-MAX paths for BoW."""
    dataset_tr = 'data/20news_clean/train.txt.npy'
    dataset_te = 'data/20news_clean/test.txt.npy'
    vocab_file = 'data/20news_clean/vocab.pkl'
    train_csv = 'data/20news_clean/final_train_processed.csv'
    test_csv = 'data/20news_clean/final_test_processed.csv'
    return dataset_tr, dataset_te, vocab_file, train_csv, test_csv

#Load BoW data from CSVs
def load_bow_from_csv(train_csv, test_csv, max_features=20000):
    texts_tr, texts_te = load_text_csvs(train_csv, test_csv)
    vectorizer = CountVectorizer(max_features=max_features, stop_words='english')
    bow_tr = vectorizer.fit_transform(texts_tr).toarray().astype('float32')
    bow_te = vectorizer.transform(texts_te).toarray().astype('float32')

    #vocab: word -> id
    vocab = vectorizer.vocabulary_
    return bow_tr, bow_te, vocab

def load_text_csvs(train_csv, test_csv):
    
    #Load preprocessed text from the CSVs you provided.Expects a 'text' column.
    if not files_exist(train_csv, test_csv):
        raise FileNotFoundError(f"Missing CSVs: {train_csv} or {test_csv}")
    df_tr = pd.read_csv(train_csv)
    df_te = pd.read_csv(test_csv)
    #Ensure 'text' column exists and fill NaN
    texts_tr = [str(t) for t in df_tr['text'].fillna("")]
    texts_te = [str(t) for t in df_te['text'].fillna("")]
    return texts_tr, texts_te

def load_sbert_embeddings_from_csv(train_csv, test_csv, model_name='all-MiniLM-L6-v2'):
   
    #Load the CSVs and encode texts with SBERT.
    texts_tr, texts_te = load_text_csvs(train_csv, test_csv)
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise ImportError("sentence-transformers is not installed.") from e

    print(f"[SBERT] Loading model: {model_name}")
    sbert = SentenceTransformer(model_name)

    print(f"[SBERT] Encoding {len(texts_tr)} train / {len(texts_te)} test docs...")
    data_tr = sbert.encode(texts_tr, convert_to_numpy=True, batch_size=64)
    data_te = sbert.encode(texts_te, convert_to_numpy=True, batch_size=64)
    input_dim = data_tr.shape[1]
    return data_tr.astype('float32'), data_te.astype('float32'), input_dim

#One-hot encoding 
def onehot(data, min_length):
    return np.bincount(data, minlength=min_length)

#Mini-batch generator
def create_minibatch(data, batch_size):
    rng = np.random.RandomState(10)
    while True:
        ixs = rng.randint(data.shape[0], size=batch_size)
        yield data[ixs]

#Mini-batch generator for paired data (BoW + embeddings)
def create_minibatch_pair(bow, emb, batch_size):
    rng = np.random.RandomState(10)
    n = bow.shape[0]
    assert emb.shape[0] == n
    while True:
        ixs = rng.randint(n, size=batch_size)
        yield bow[ixs], emb[ixs]

#Network Architecture 
def make_network(layer1=100, layer2=100, num_topics=50, bs=200, eta=0.002, input_dim=None):
    network_architecture = dict(
        n_hidden_recog_1=layer1,
        n_hidden_recog_2=layer2,
        n_hidden_gener_1=input_dim,
        n_input=input_dim,
        n_z=num_topics
    )
    return network_architecture, bs, eta

#Print topics 
def print_top_words(beta, feature_names, n_top_words=10):
    print('---------------Printing the Topics------------------')
    for i in range(len(beta)):
        print(" ".join([feature_names[j] for j in beta[i].argsort()[:-n_top_words - 1:-1]]))
    print('---------------End of Topics------------------')

#Perplexity 
def calcPerp(model, input_mode='bow'):
    #Perplexity only applies to discrete BoW data
    if input_mode =='sbert':
        print("[SBERT] Skipping perplexity calculation (not applicable for continuous embeddings)")
        return None
    
    cost = []
    for doc in docs_te:
        doc_raw = doc.astype('float32')
        n_d = np.sum(doc_raw)
        if n_d == 0:
            continue
        c = model.test(doc_raw)
        cost.append(c / n_d)
    ppl = np.exp(np.mean(np.array(cost)))
    print('The approximated perplexity is: ', ppl)
    return ppl

def train(network_architecture, minibatches, model_type='prodlda',
          learning_rate=0.001, batch_size=200, training_epochs=100,
          prior='dirichlet', bn=False, keep_prob=1.0,
          lambda_div=0.0, alpha=1.0, beta=1.0,
          input_type='bow', mi_base=1.0, doc_emb_dim=None, n_samples_tr=None):
    """
    Training loop for RAVEN-MAX: a hybrid neural topic model combining:
    
    1. **ProdLDA Foundation**: VAE-based topic model with:
       - Logistic-Normal prior approximation of Dirichlet
       - Reparameterization trick for latent topic distributions
       - Cross-entropy reconstruction loss for discrete BoW
    
    2. **Reinforcement Learning Integration** (RL-for-Topic-Models):
       - Weighted ELBO with alpha (reconstruction) and beta (KL divergence)
       - KL annealing from 0 to 1 over first 50% of training
       - Monitoring topic coherence (NPMI) and diversity metrics
    
    3. **NeuroMax Enhancement** (Mutual Information + Group Regularization):
       - Contrastive MI loss (InfoNCE) between topic proportions and document representations
       - Document embeddings: SBERT (384-dim) for semantic understanding
       - Group topic regularization via L1 penalty on cosine similarity (off-diagonal Gram matrix)
       - MI weight annealing from 0 to mi_base over first 30% of training
    
    4. **Hybrid Model Support**:
       - BoW reconstruction target (vocabulary size input dimension)
       - Semantic MI target from document embeddings (doc_emb_dim)
       - Enables coherence evaluation while leveraging pretrained language models

    """
    tf.compat.v1.reset_default_graph()

    if model_type == 'prodlda':
        vae = prodlda.VAE(
            network_architecture,
            transfer_fct=tf.nn.elu,          #new activation for hidden layers
            learning_rate=learning_rate,
            batch_size=batch_size,
            prior=prior,
            use_batch_norm=bn,
            alpha=alpha,
            beta=beta,
            lambda_div=lambda_div,           #group/topic diversity penalty
            input_type=input_type,
            doc_emb_dim=doc_emb_dim   #NEW entry for hybrid model
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    if n_samples_tr is None:
        raise ValueError("n_samples_tr must be provided to train()")

    input_mode_hybrid = (doc_emb_dim is not None) and (input_type == "bow")#hybrid mode

    emb = None
    for epoch in range(training_epochs):
        avg_cost = 0.0
        total_batch = int(n_samples_tr / batch_size)

        # KL Annealing (Standard VAE trick for improved convergence) 
        # Ramp KL divergence weight from 0 to 1 over first 50% of training epochs.
        # This annealing schedule helps the model learn meaningful representations early
        # without being immediately constrained to the prior, reducing posterior collapse.
        # Widely adopted in VAE literature and validated in ProdLDA / RL-for-Topic-Models.
        kl_anneal = min(1.0, epoch / (training_epochs * 0.5))

        # MI Annealing (NeuroMax-style gradual integration) 
        # Gradually activate the mutual information regularization term between:
        #   - Topic proportions (latent z_mean)
        #   - Document embeddings (SBERT or normalized BoW)
        # Ramp from 0 to mi_base over first 30% of training to ensure stable learning.
        # This allows the model to first learn BoW reconstruction, then align with semantics.
        mi_factor = min(1.0, epoch / (training_epochs * 0.3))
        current_mi_weight = mi_base * mi_factor

        for i in range(total_batch):
            #Get next mini-batch
            if input_mode_hybrid:
                batch_bow, batch_sbert = next(minibatches)
                batch_xs = batch_bow.astype('float32')     #reconstruction target = BoW
                batch_embs = batch_sbert.astype('float32') #MI target = SBERT embeddings
            else:
                batch_xs = next(minibatches).astype('float32')
                if input_type == 'continuous':
                    batch_embs = batch_xs
                else:
                    row_sums = np.maximum(1.0, batch_xs.sum(axis=1, keepdims=True))
                    batch_embs = batch_xs / row_sums
            # Set the MI weight for this minibatch optimization step
            mi_w = current_mi_weight
            
            # One Training Step: Minimize Total Cost ===
            # The VAE optimizer minimizes a multi-objective loss combining:
            #
            # total_cost = ELBO + lambda_div * diversity_penalty + mi_weight * InfoNCE_MI
            #
            # where:
            #   ELBO = alpha * recon_loss + beta * kl_anneal * kl_loss
            #   
            #   recon_loss = Cross-entropy for BoW reconstruction (or MSE for continuous embeddings)
            #   kl_loss = Divergence between latent posterior and Logistic-Normal prior
            #   diversity_penalty = L1 norm of off-diagonal Gram matrix (topic dissimilarity)
            #   InfoNCE_MI = Contrastive loss aligning topics with document embeddings
            #
            # This design integrates:
            #   - ProdLDA: Foundation topic modeling with discrete text
            #   - RL-for-Topic: Weighted ELBO for controllable reconstruction/KL tradeoff
            #   - NeuroMax: MI-based alignment to semantic embeddings + group regularization
            #
            opt, cost, emb = vae.sess.run(
                [vae.optimizer,
                 vae.cost,
                 vae.network_weights['weights_gener']['h2']],
                feed_dict={
                    vae.x: batch_xs,
                    vae.doc_emb: batch_embs,
                    vae.mi_weight: mi_w,
                    vae.keep_prob: keep_prob,
                    vae.kl_anneal: kl_anneal,
                }
            )

            avg_cost += cost / n_samples_tr * batch_size

            if np.isnan(avg_cost):
                print(epoch, i, np.sum(batch_xs, 1).astype(int), batch_xs.shape)
                print('Encountered NaN, stopping training. Check learning rate or momentum.')
                sys.exit()

        if epoch % 5 == 0:
            print(f"Epoch: {epoch+1:04d} cost= {avg_cost:.9f}")

    return vae, emb

def _clean_for_coherence(text, vocab=None):
    """
    Clean a document for NPMI-based coherence evaluation.
    Matches the preprocessing used in ProdLDA experiments.
    """
    if not isinstance(text, str):
        return []

    #Lowercase
    text = text.lower()
    #Remove non-alphabetic characters
    text = re.sub(r"[^a-z\s]", " ", text)
    #Tokenize
    tokens = word_tokenize(text)
    #Remove stopwords and short tokens
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    #Lemmatize (word-level normalization)
    tokens = [_lemm.lemmatize(t) for t in tokens]
    #Keep only words that appear in vocabulary 
    if vocab is not None:
        tokens = [t for t in tokens if t in vocab]

    return tokens

class NPMICache:
    """
    Cache segmentation presence matrices to avoid rebuilds across epochs.
    Keyed by (mode, window_size, needed_words_signature, num_docs).
    """
    def __init__(self, max_items=4):
        self.store = {}
        self.order = []
        self.max_items = max_items
    def get(self, key):
        return self.store.get(key, None)
    def put(self, key, value):
        self.store[key] = value
        self.order.append(key)
        if len(self.order) > self.max_items:
            old = self.order.pop(0)
            self.store.pop(old, None)

_NPMI_CACHE = NPMICache(max_items=4)

def _extract_topics_from_emb(emb, vocab, top_n):
    emb_norm = emb / (emb.sum(axis=1, keepdims=True) + 1e-10)
    feature_names = [w for w, i in sorted(vocab.items(), key=lambda x: x[1])]
    topics = [[feature_names[i] for i in topic.argsort()[-top_n:][::-1]] for topic in emb_norm]
    return topics

def _load_and_clean_texts(texts_csv, vocab):
    try:
        df = pd.read_csv(texts_csv)
        raw = df["text"].fillna("").astype(str).tolist()
    except FileNotFoundError:
        print(f"[Coherence] {texts_csv} not found. Returning [].")
        return []
    docs = [_clean_for_coherence(t, vocab=vocab) for t in raw]
    docs = [d for d in docs if len(d) >= 5]
    return docs

def _build_presence_matrix(docs, needed_words, mode="window", window_size=20):
    needed_words = sorted(list(needed_words))
    id_map = {w: i for i, w in enumerate(needed_words)}
    segments = []
    if mode == "window":
        for doc in docs:
            L = len(doc)
            if L >= window_size:
                for start in range(L - window_size + 1):
                    win = doc[start:start + window_size]
                    win_set = {w for w in win if w in id_map}
                    if win_set:
                        segments.append([id_map[w] for w in win_set])
            else:
                win_set = {w for w in doc if w in id_map}
                if win_set:
                    segments.append([id_map[w] for w in win_set])
    elif mode == "document":
        for doc in docs:
            doc_set = {w for w in doc if w in id_map}
            if doc_set:
                segments.append([id_map[w] for w in doc_set])
    else:
        raise ValueError("mode must be 'window' or 'document'")
    if not segments:
        return np.zeros((0, len(needed_words)), dtype=np.bool_), needed_words
    S = np.zeros((len(segments), len(needed_words)), dtype=np.bool_)
    for r, idxs in enumerate(segments):
        S[r, idxs] = True
    return S, needed_words

def _npmi_from_presence_numpy(S):
    N = float(S.shape[0])
    if N == 0:
        return np.zeros((0, 0), dtype=np.float32), None, None
    c1 = S.sum(axis=0).astype(np.float32)      #[M]
    c12 = (S.T @ S).astype(np.float32)         #[M, M]
    p1 = c1 / N
    p12 = c12 / N
    eps = 1e-12
    p1_safe = np.clip(p1, eps, 1.0)
    p12_safe = np.clip(p12, eps, 1.0)
    denom = -np.log(p12_safe)
    pmi = np.log(p12_safe / (p1_safe[:, None] * p1_safe[None, :]))
    npmi = np.where(denom > 0, pmi / denom, 0.0)
    if npmi.shape[0] == npmi.shape[1]:
        np.fill_diagonal(npmi, 1.0)
    return npmi.astype(np.float32), p1, p12

def _npmi_from_presence_torch(S, device="cpu"):
    torch = _try_torch()
    if torch is None:
        return _npmi_from_presence_numpy(S)
    S_t = torch.from_numpy(S.astype(np.float32)).to(device)
    N = float(S_t.shape[0])
    if N == 0:
        return np.zeros((0, 0), dtype=np.float32), None, None
    c1 = S_t.sum(dim=0)
    c12 = S_t.T @ S_t
    p1 = c1 / N
    p12 = c12 / N
    eps = 1e-12
    p1_safe = torch.clamp(p1, min=eps, max=1.0)
    p12_safe = torch.clamp(p12, min=eps, max=1.0)
    denom = -torch.log(p12_safe)
    pmi = torch.log(p12_safe / (p1_safe[:, None] * p1_safe[None, :]))
    npmi_t = torch.where(denom > 0, pmi / denom, torch.zeros_like(denom))
    idx = torch.arange(npmi_t.shape[0], device=device)
    npmi_t[idx, idx] = 1.0
    return npmi_t.detach().cpu().numpy().astype(np.float32), \
           p1.detach().cpu().numpy(), p12.detach().cpu().numpy()

def _try_torch():
    """Return torch if available, else None (avoid hard dependency)."""
    try:
        import torch
        return torch
    except Exception:
        return None

def compute_npmi_vectorized(
    emb,
    vocab,
    top_n=10,
    mode="document",       #{"window","document"}
    window_size=20,      #sliding window size when mode="window"
    texts_csv=None,
    device="cpu",
    use_gpu_if_available=True
):
    """
    Fast NPMI coherence (vectorized + caching), aligned with common evaluation:
    -K=10 words per topic (default)
    -sliding window (w=20) or document co-occurrence
    -average pairwise NPMI per topic, then across topics
    """
    topics = _extract_topics_from_emb(emb, vocab, top_n)
    needed_words = set(w for topic in topics for w in topic)
    if not needed_words:
        return 0.0, []

    docs = _load_and_clean_texts(texts_csv, vocab)
    if not docs:
        print("[Coherence] No valid docs after cleaning.")
        return 0.0, []

    key = (mode, int(window_size), frozenset(needed_words), len(docs))
    cached = _NPMI_CACHE.get(key)
    if cached is None:
        S, ordered_needed = _build_presence_matrix(docs, needed_words, mode=mode, window_size=window_size)
        _NPMI_CACHE.put(key, (S, ordered_needed))
    else:
        S, ordered_needed = cached

    torch_mod = _try_torch()
    use_torch = (device != "cpu") and (torch_mod is not None) and use_gpu_if_available
    if use_torch:
        npmi_mat, p1, p12 = _npmi_from_presence_torch(S, device=device)
    else:
        npmi_mat, p1, p12 = _npmi_from_presence_numpy(S)

    id_map = {w: i for i, w in enumerate(ordered_needed)}
    topic_scores = []
    for topic in topics:
        idxs = [id_map[w] for w in topic if w in id_map]
        if len(idxs) < 2:
            topic_scores.append(0.0); continue
        sub = npmi_mat[np.ix_(idxs, idxs)]
        off_diag = sub[~np.eye(len(idxs), dtype=bool)]
        topic_scores.append(float(off_diag.mean()) if off_diag.size else 0.0)

    coherence = float(np.mean(topic_scores)) if topic_scores else 0.0
    print(f"[Coherence] NPMI ({mode}, K={top_n}, w={window_size}) = {coherence:.4f}")
    return coherence, topic_scores

#add a function to compute diversity that computes the ratio of unique words in top N words across all topics
def compute_topic_diversity(emb, vocab, top_n=10):
    """
    Topic Diversity (TD) – proportion of unique top-N words across all topics,
    as used in many AVITM/NTM follow-up works.
    """
    emb_norm = emb / emb.sum(axis=1, keepdims=True)
    num_topics, vocab_size = emb_norm.shape

    top_indices = np.argsort(-emb_norm, axis=1)[:, :top_n]  #[K, top_n]
    unique_words = len(np.unique(top_indices))

    return unique_words / float(num_topics * top_n)

def main(argv):
    setup_gpu()
    global docs_tr, docs_te, vocab, n_samples_tr, n_samples_te
    
    #Original defaults
    m, f, s, t, b, r, e = '', 100, 100, 50, 200, 0.002, 100
    prior, bn = 'dirichlet', False
    #hyperparameters and mode
    input_mode = 'bow'   #default: do not change existing BoW pipeline
    alpha, beta, lambda_div = 1.0, 1.0, 0.0  #lambda_div=0.0 by default (disable diversity penalty)

    try:
        opts, args = getopt.getopt(
            argv, "hpnm:f:s:t:b:r:e:",
            ["model=", "layer1=", "layer2=", "num_topics=",
             "batch_size=", "learning_rate=", "training_epochs=",
             "prior=", "bn=", "input_mode=", "alpha=", "beta=", "lambda_div="]  
        )
    except getopt.GetoptError:
        print('Usage: python run.py -m <model> -f <#units> -s <#units> -t <#topics> '
              '-b <batch_size> -r <learning_rate> -e <training_epochs> '
              '--prior=<dirichlet|gaussian> --bn=<True|False> '
              '--input_mode=<bow|sbert> --alpha=<float> --beta=<float> --lambda_div=<float>')
        sys.exit(2)

    for opt, arg in opts:
        if opt == '-h':
            print('Usage: python run.py -m <model> -f <#units> -s <#units> -t <#topics> '
                  '-b <batch_size> -r <learning_rate> -e <training_epochs> '
                  '--prior=<dirichlet|gaussian> --bn=<True|False> '
                  '--input_mode=<bow|sbert> --alpha=<float> --beta=<float> --lambda_div=<float>')
            sys.exit()
        elif opt == '-p':
            print('Running default ProdLDA settings...')
            m, f, s, t, b, r, e = 'prodlda', 100, 100, 50, 200, 0.002, 100
        elif opt == "-m": m = arg
        elif opt == "-f": f = int(arg)
        elif opt == "-s": s = int(arg)
        elif opt == "-t": t = int(arg)
        elif opt == "-b": b = int(arg)
        elif opt == "-r": r = float(arg)
        elif opt == "-e": e = int(arg)
        elif opt == "--prior": prior = arg.lower()
        elif opt == "--bn": bn = (arg.lower() == "true")
        elif opt == "--input_mode": input_mode = arg.lower().strip()
        elif opt == "--alpha": alpha = float(arg)
        elif opt == "--beta": beta = float(arg)
        elif opt == "--lambda_div": lambda_div = float(arg)
        
    #BoW baseline paths
    dataset_tr, dataset_te, vocab_file, train_csv, test_csv = load_bow_paths()

    #Always load BoW 
    data_tr = np.load(dataset_tr, allow_pickle=True, encoding="latin1")
    data_te = np.load(dataset_te, allow_pickle=True, encoding="latin1")
    vocab_local = pickle.load(open(vocab_file, "rb"))
    vocab_size = len(vocab_local)
    print('Converting data to one-hot representation')
    bow_tr = np.array([onehot(doc.astype('int'), vocab_size) for doc in data_tr if np.sum(doc) != 0])
    bow_te = np.array([onehot(doc.astype('int'), vocab_size) for doc in data_te if np.sum(doc) != 0])
    vocab = vocab_local

    #Decide input features based on mode 
    if input_mode == 'bow':
        docs_tr, docs_te = bow_tr.astype('float32'), bow_te.astype('float32')
        input_dim = docs_tr.shape[1]
        sbert_tr = sbert_te = None
        sbert_dim = None
        print("[Input] Mode: BoW (unchanged)")
    elif input_mode == 'sbert':
        try:
            sbert_tr, sbert_te, input_dim = load_sbert_embeddings_from_csv(
                train_csv=train_csv,
                test_csv=test_csv,
                model_name='all-MiniLM-L6-v2'
            )
            docs_tr, docs_te = sbert_tr, sbert_te
            print("[Input] Mode: SBERT (CSV-based, no change to BoW files)")
        except Exception as e:
            print(f"[SBERT] Failed ({e}). Falling back to BoW.")
            docs_tr, docs_te = bow_tr.astype('float32'), bow_te.astype('float32')
            input_dim = docs_tr.shape[1]
            input_mode = 'bow'

    elif input_mode == 'hybrid':
        #Build BoW from the SAME CSV texts used for SBERT
        bow_tr_csv, bow_te_csv, vocab_csv = load_bow_from_csv(
            train_csv=train_csv,
            test_csv=test_csv,
            max_features=20000
        )
        vocab = vocab_csv
        docs_tr, docs_te = bow_tr_csv, bow_te_csv
        input_dim = docs_tr.shape[1]

        sbert_tr, sbert_te, sbert_dim = load_sbert_embeddings_from_csv(
            train_csv=train_csv,
            test_csv=test_csv,
            model_name='all-MiniLM-L6-v2'
        )
        print("[Input] Mode: HYBRID (CSV BoW decoder + CSV SBERT MI)")

    else:
        print(f"[Input] Unknown mode '{input_mode}', using BoW.")
        docs_tr, docs_te = bow_tr.astype('float32'), bow_te.astype('float32')
        input_dim = docs_tr.shape[1]
        sbert_tr = sbert_te = None
        sbert_dim = None
        input_mode = 'bow'

    n_samples_tr, n_samples_te = docs_tr.shape[0], docs_te.shape[0]

    print('Data Loaded')
    print('Dim Training Data', docs_tr.shape)
    print('Dim Test Data', docs_te.shape)

    #Create minibatches based on input mode bow / sbert / hybrid
    if input_mode == 'hybrid':
        minibatches = create_minibatch_pair(docs_tr.astype('float32'), sbert_tr.astype('float32'), batch_size=b)
    else:
        minibatches = create_minibatch(docs_tr.astype('float32'), batch_size=b)

    network_architecture, batch_size, learning_rate = make_network(f, s, t, b, r, input_dim=input_dim)
    print(network_architecture)
    print(opts)

    #rate that we want to use for training (0.7 means 30% dropout)
    DROPOUT_KP = 0.7
    
    #Map input_mode to input_type for VAE: BoW vs continuous embeddings 
    vae_input_type = 'bow' if input_mode in ['bow', 'hybrid'] else 'continuous'
    
    #Train (pass alpha, beta, lambda_div, input_type)
    vae, emb = train(
    network_architecture, minibatches, m,
    training_epochs=e, batch_size=batch_size,
    learning_rate=learning_rate,
    prior=prior, bn=bn,
    keep_prob=DROPOUT_KP,
    alpha=alpha, beta=beta,
    lambda_div=lambda_div,
    input_type=vae_input_type,
    mi_base=1.0,   #from NeuroMax / NTM-DMIE MI idea
    doc_emb_dim=(sbert_dim if input_mode == 'hybrid' else None),#pass SBERT dim for hybrid model only
    n_samples_tr=n_samples_tr
    )

    #Pass 0.7 here for training
    #try {0.5, 1.0, 2.0} for mi_base later
    #Topics & metrics
    if input_mode in ['bow', 'hybrid']:
        features = list(zip(*sorted(vocab.items(), key=lambda x: x[1])))[0]
        print_top_words(emb, features)
    else:
        print("[SBERT] Skipping print_top_words (no BoW decoder).")

    #Coherence: using new vectorized function
    print("The model is trained, now calculating the perplexity and coherence score...")

    coherence = None
    per_topic = None

    #Coherence only valid when emb is topic-word (BoW or Hybrid)
    if input_mode in ["bow", "hybrid"]:
        try:
            coherence, per_topic = compute_npmi_vectorized(
                emb, vocab,
                top_n=10,
                mode="document",
                window_size=50,
                texts_csv=train_csv,
                device="cpu"
            )
            print(f"[Coherence] NPMI computed. Overall = {coherence:.4f}")
            if per_topic:
                print(
                    f"[Coherence] Per-topic NPMI: min={np.min(per_topic):.4f}, "
                    f"max={np.max(per_topic):.4f}, mean={np.mean(per_topic):.4f}"
                )
        except Exception as e:
            print(f"[Coherence] Could not compute NPMI: {e}")
    else:
        print("[SBERT] Skipping NPMI coherence (decoder not over vocabulary).")

    #Perplexity (valid for bow + hybrid; your calcPerp already skips sbert)
    calcPerp(vae, input_mode=input_mode)

    #Topic Diversity & Topic Quality (only for bow + hybrid)
    if input_mode in ["bow", "hybrid"]:
        try:
            td = compute_topic_diversity(emb, vocab, top_n=10)
            print(f"Topic Diversity (unique top words): {td:.4f}")

            if coherence is not None:
                tq = coherence * td
                print(f"Topic Quality (coh × div): {tq:.4f}")
            else:
                print("[Topic Quality] Skipped (coherence not available).")
        except Exception as e:
            print(f"[Diversity] Could not compute top-word diversity/quality: {e}")
    else:
        print("[SBERT] Skipping diversity/topic-quality (no BoW topics).")

    print("All done.")

if __name__ == "__main__":
    main(sys.argv[1:])