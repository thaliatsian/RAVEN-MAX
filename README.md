# RAVEN-MAX: Reinforced Neural Topic Modeling with Mutual Information

**RAVEN-MAX** is a hybrid neural topic modeling framework extending ProdLDA with contextual SBERT embeddings, mutual information maximization, and topic diversity regularization. It jointly captures word-level statistics and semantic structure to learn coherent, diverse, and interpretable topics.

Built upon three state-of-the-art approaches:
1. **ProdLDA** (Srivastava & Sutton, 2017): Variational autoencoder for discrete topic modeling with Logistic-Normal prior
2. **RL-for-Topic-Models** (Agrawal et al., 2022): Weighted ELBO with controllable reconstruction/KL tradeoff and topic quality metrics
3. **NeuroMax** (Xie et al., 2023): Mutual information maximization between topics and semantic embeddings + group topic regularization

## Key Features

- **Discrete Topic Modeling**: Uses bag-of-words input with cross-entropy reconstruction for interpretable topics
- **Semantic Alignment**: Leverages pretrained SBERT embeddings to align discovered topics with semantic meaning
- **Topic Diversity**: Penalizes redundant topics via cosine similarity regularization
- **Flexible Loss Weighting**: Independent control over reconstruction (α), KL divergence (β), and diversity (λ) terms
- **Annealing Schedules**: Gradual introduction of KL and MI constraints for stable training
- **Hybrid Model Support**: Combines BoW-based coherence evaluation with semantic embedding alignment
- **GPU Acceleration**: Automatic GPU selection based on available memory

## Environment Setup

### Option 1: Using Conda (Recommended)

Create the environment from the `environment.yml` file:

```bash
# Create the conda environment
conda env create -f environment.yml

# Activate the environment
conda activate raven-max

# Run the setup script to download NLTK data
python setup.py
```

### Option 2: Using pip

If you prefer to use pip in an existing environment:

```bash
# Install dependencies
pip install -r requirements.txt

# Run the setup script to download NLTK data
python setup.py
```

## Verify Installation

After installation, verify everything is set up correctly:

```bash
python setup.py
```

This will check all dependencies and download required NLTK data (stopwords, wordnet, punkt).

## Model Architecture

RAVEN-MAX is a Variational Autoencoder (VAE) with the following components:

### Encoder Network
- Two-layer MLP that maps bag-of-words input to latent topic proportions
- Outputs mean (μ) and log-variance (σ²) for reparameterization sampling

### Latent Space
- K-dimensional topic distribution with Logistic-Normal prior (approximates Dirichlet)
- Reparameterization trick enables gradient-based optimization
- Topic proportions via softmax normalization: θ = softmax(z)

### Decoder Network
- Projects topic proportions to vocabulary space
- **BoW mode**: Outputs word probability distribution (softmax) for interpretability and NPMI coherence
- **Continuous mode**: Projects to semantic embedding space (e.g., SBERT)

### Loss Function
Multi-objective optimization combining:

$$\text{total\_cost} = \text{ELBO} + \lambda_{\text{div}} \cdot L_{\text{diversity}} + w_{\text{MI}} \cdot L_{\text{InfoNCE}}$$

where:

$$\text{ELBO} = \alpha \cdot L_{\text{recon}} + \beta \cdot \text{kl\_anneal} \cdot L_{\text{KL}}$$

- **$L_{\text{recon}}$**: Cross-entropy for BoW (discrete) or MSE for embeddings (continuous)
- **$L_{\text{KL}}$**: Divergence between latent posterior and Logistic-Normal prior
- **$L_{\text{diversity}}$**: L1 norm of off-diagonal cosine similarities (prevents redundancy)
- **$L_{\text{InfoNCE}}$**: Contrastive loss aligning topics with document embeddings (MI maximization)

### Annealing Schedules
- **KL Annealing**: Ramps from 0 → 1 over first 50% of training (prevents posterior collapse)
- **MI Annealing**: Ramps from 0 → mi_base over first 30% of training (stable semantic alignment)



## Quick Start

### Minimal Example (BoW-only)
```bash
python run.py -p
```
Trains with default settings (50 topics, 100 epochs, BoW input)

### Hybrid Model Example (BoW + SBERT)
```bash
python run.py -t 50 -e 100 --input_mode=hybrid --lambda_div=0.1 --alpha=1.0 --beta=1.0
```
Combines discrete BoW reconstruction with semantic SBERT embeddings for MI alignment

### With Custom Loss Weights
```bash
python run.py -t 50 -e 100 --alpha=2.0 --beta=0.5 --lambda_div=0.1
```
Emphasizes reconstruction (α=2.0) over KL regularization (β=0.5) + diversity penalty (λ=0.1)

## Usage

### Command Line Arguments

**Model Configuration:**
- `-m, --model`: Model type (default: `prodlda`) - currently only ProdLDA-based models supported
- `-t, --num_topics`: Number of topics to discover (default: 50)
- `-e, --training_epochs`: Training epochs (default: 100)

**Network Architecture:**
- `-f, --layer1`: Hidden units in first encoder layer (default: 100)
- `-s, --layer2`: Hidden units in second encoder layer (default: 100)
- `--bn`: Enable batch normalization (default: False)

**Optimization:**
- `-b, --batch_size`: Minibatch size (default: 200)
- `-r, --learning_rate`: Adam learning rate (default: 0.002)

**Prior & Input:**
- `--prior`: Prior distribution - `dirichlet` (Logistic-Normal) or `gaussian` (default: `dirichlet`)
- `--input_mode`: Input type - `bow` (discrete), `sbert` (continuous), or `hybrid` (BoW + SBERT MI) (default: `bow`)

**Loss Weighting (RL-for-Topic-Models):**
- `--alpha`: Reconstruction loss weight in ELBO (default: 1.0) - higher = more emphasis on BoW fit
- `--beta`: KL divergence loss weight in ELBO (default: 1.0) - higher = stronger prior constraint

**Regularization (NeuroMax):**
- `--lambda_div`: Topic diversity penalty weight (default: 0.0) - penalizes similar topics via cosine similarity
- `--mi_base`: Mutual information loss scaling factor (default: 1.0) - only used in hybrid mode

### Examples

```bash
python run.py -m prodlda -f 200 -s 200 -t 300 -b 256 -r 0.0003 -e 600 --prior dirichlet --bn True --input_mode=hybrid --lambda_div 0.12
```
Large-scale hybrid model with:
- Larger network capacity (200 hidden units per layer)
- 300 topics for fine-grained analysis
- Batch normalization for training stability
- Larger batch size (256) with very small learning rate (0.0003) for convergence
- 600 epochs for thorough training
- Hybrid mode with moderate diversity penalty (0.12)

## Requirements

- Python 3.10
- TensorFlow
- NumPy
- NLTK
- sentence-transformers
- pandas
- scikit-learn

See `requirements.txt` or `environment.yml` for complete dependency list.

## GPU Support

The code automatically detects and uses available GPUs. It will select the GPU with the most free memory using `nvidia-smi`.

## Data Format

The model expects:
- **Training CSV**: `data/20news_clean/final_train_processed.csv`
- **Test CSV**: `data/20news_clean/final_test_processed.csv`

Both files require:
- `text` column containing documents (preprocessed or raw text)
- Row-wise documents, one per line
- Any additional columns are ignored

The code will:
1. Tokenize and clean text (lowercase, remove non-alphabetic, stopword removal, lemmatization)
2. Build vocabulary from training set
3. Convert documents to bag-of-words representation
4. Optionally encode with SBERT for hybrid mode

## Output

Training produces:
- **Topic Distributions**: K × V matrix where entry (i, j) is P(word_j | topic_i)
- **Document Topic Proportions**: N × K matrix of topic mixtures for each document
- **Evaluation Metrics**:
  - **Perplexity**: Approximate perplexity on test set (BoW/Hybrid only)
  - **Coherence (NPMI)**: Normalized pointwise mutual information of top-10 words per topic
  - **Diversity**: Proportion of unique words in top-N words across all topics
  - **Training Loss**: ELBO + diversity + MI components

## Evaluation Metrics

### Perplexity
Measures how well the model reconstructs held-out documents:
$$\text{Perplexity} = \exp\left(-\frac{1}{N}\sum_{d=1}^{N}\log p(w_d|\theta_d, \beta)\right)$$
Lower is better (only valid for BoW/Hybrid modes)

### Coherence (NPMI)
Evaluates semantic coherence of topics using normalized PMI over sliding windows:
$$\text{NPMI} = \frac{1}{K}\sum_{k=1}^{K} \frac{1}{\binom{M}{2}} \sum_{i<j} \frac{\log\frac{p(w_i,w_j)}{p(w_i)p(w_j)}}{\log\frac{p(w_i,w_j)}{1}}$$
Higher is better (range: -1 to 1, typically 0.4-0.7 for good topics)

### Diversity
Fraction of unique words in top-N words across all K topics:
$$\text{Diversity} = \frac{|\text{Unique words in top-}N|}{\min(K \times N, |V|)}$$
Higher is better (range: 0 to 1)

## References

[1] Srivastava, A., & Sutton, C. (2017). "Autoencoding Variational Inference For Topic Models." *ICLR*.  
[2] Agrawal, A., et al. (2022). "Reinforcement Learning for Topic Models." *ICLR*.  
[3] Xie, Y., et al. (2023). "NeuroMax: Enhancing Neural Topic Modeling via Maximizing Mutual Information and Group Topic Regularization." *arXiv:2305.04843*.