import numpy as np
import tensorflow as tf

#Disable eager execution for TF1-style code
tf.compat.v1.disable_eager_execution()
tf.compat.v1.reset_default_graph()

#initialization function weights
def xavier_init(fan_in, fan_out, constant=1):
    low = -constant * np.sqrt(6.0 / (fan_in + fan_out))
    high = constant * np.sqrt(6.0 / (fan_in + fan_out))
    return tf.compat.v1.random_uniform((fan_in, fan_out),
                                       minval=low, maxval=high,
                                       dtype=tf.float32)

class VAE(object):
    """
    Variational Autoencoder for Neural Topic Modeling (RAVEN-MAX).
    
    Combines ProdLDA with enhancements from RL-for-Topic-Models and NeuroMax:
    
    **Model Architecture:**
    - Encoder: 2-layer MLP → continuous latent topic proportions (K-dim)
    - Prior: Logistic-Normal approximation of Dirichlet(alpha=1)
    - Decoder: Softmax over vocabulary (BoW) or dense projection (continuous embeddings)
    - Latent variable: z ~ N(μ, σ²) reparameterized to topic distribution via softmax(z)
    
    **Loss Components:**
    1. Reconstruction Loss:
       - BoW mode: Cross-entropy loss on softmax-normalized decoder output
       - Continuous mode: MSE loss for semantic embedding reconstruction
    
    2. KL Divergence:
       - Logistic-Normal → Dirichlet prior divergence
       - Annealed over training to prevent posterior collapse
    
    3. Topic Diversity Penalty (NeuroMax-inspired):
       - L1 norm of off-diagonal cosine similarity in topic-word matrix
       - Encourages dissimilar topics to prevent redundancy
    
    4. Mutual Information Loss (NeuroMax):
       - InfoNCE contrastive loss between topic proportions and document embeddings
       - Aligns discovered topics with semantic structure
    
    **Hybrid Model Support:**
    - BoW input: Vocabulary-size continuous vectors (normalized counts)
    - Reconstruction target: Discrete word distributions (softmax output)
    - Semantic target (optional): Document embeddings from SBERT (doc_emb_dim)
    - Enables both discrete coherence metrics and semantic alignment
    
    References:
      [1] Srivastava & Sutton (2017): Autoencoding Variational Inference For Topic Models
      [2] Agrawal et al. (2022): Reinforcement Learning for Topic Models
      [3] Xie et al. (2023): NeuroMax - Enhancing Neural Topic Modeling via Mutual Information
    """
    def __init__(self, network_architecture, transfer_fct= tf.nn.softplus,
                 learning_rate=0.001, batch_size=100,
                 prior='dirichlet', use_batch_norm=False, alpha=1.0, beta=1.0, lambda_div=0.0,
                 input_type='bow',  doc_emb_dim=None):
        """
        Initialize RAVEN-MAX VAE for topic modeling.
        
        Args:
            network_architecture (dict): Network layer sizes {n_input, n_hidden_recog_1, n_hidden_recog_2, n_z}
            transfer_fct: Activation function for encoder layers (default: softplus as in ProdLDA)
            learning_rate (float): Adam optimizer learning rate
            batch_size (int): Minibatch size for training
            prior (str): Prior type - 'dirichlet' (Logistic-Normal) or 'gaussian'
            use_batch_norm (bool): Apply batch normalization to hidden layers
            alpha (float): Weight for reconstruction loss in ELBO (RL-for-Topic-Models)
            beta (float): Weight for KL divergence in ELBO (RL-for-Topic-Models)
            lambda_div (float): Weight for topic diversity penalty (NeuroMax)
            input_type (str): 'bow' for discrete, 'continuous' for embeddings
            doc_emb_dim (int): Dimension of document embeddings for MI loss (NeuroMax hybrid model)
        
        Default loss weights: alpha=1.0 (recon), beta=1.0 (KL), lambda_div=0.0 (disabled)
        These are annealed and adjusted during training via kl_anneal and mi_weight placeholders.
        """
        self.doc_emb_dim = doc_emb_dim  # Dimension of semantic embeddings (NeuroMax hybrid model)
        self.alpha = alpha if alpha is not None else 1.0  # Reconstruction loss weight (RL-for-Topic-Models)
        self.beta = beta if beta is not None else 1.0  # KL divergence loss weight (RL-for-Topic-Models)
        self.input_type = input_type.lower() if input_type else 'bow'  # 'bow' or 'continuous'
        self.network_architecture = network_architecture
        self.transfer_fct = transfer_fct
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.prior = prior.lower()
        self.use_batch_norm = use_batch_norm
        self.lambda_div = lambda_div if lambda_div is not None else 0.0  # Topic diversity penalty (NeuroMax)
        print(f"[ProdLDA] Learning Rate: {self.learning_rate}")
        print(f"[ProdLDA] Prior: {self.prior}")
        print(f"[ProdLDA] Batch Normalization: {self.use_batch_norm}")
        print(f"[ProdLDA] Input Type: {self.input_type}")
        print(f"[ProdLDA] Loss Weights - Alpha (recon): {self.alpha}, Beta (KL): {self.beta}, Lambda_div (diversity): {self.lambda_div}")

        # TensorFlow Graph placeholders
        self.x = tf.compat.v1.placeholder(tf.float32, [None, network_architecture["n_input"]])  # BoW input
        self.keep_prob = tf.compat.v1.placeholder(tf.float32)  # Dropout keep probability

        # Latent dimension parameters for Logistic-Normal prior (approximates Dirichlet)
        # Computes mean and variance of logit-normal distribution for KL divergence computation
        self.h_dim = int(network_architecture["n_z"])
        self.a = np.ones((1, self.h_dim), dtype=np.float32)
        self.mu2 = tf.constant((np.log(self.a).T - np.mean(np.log(self.a), 1)).T)
        self.var2 = tf.constant((((1.0/self.a)*(1 - (2.0/self.h_dim))).T +
                                (1.0/(self.h_dim*self.h_dim))*np.sum(1.0/self.a, 1)).T)

        self._create_network()
        self._create_loss_optimizer()

        init = tf.compat.v1.global_variables_initializer()
        self.sess = tf.compat.v1.InteractiveSession()
        self.sess.run(init)

    def _create_network(self):
        self.network_weights = self._initialize_weights(**self.network_architecture)
        self.z_mean, self.z_log_sigma_sq = \
            self._recognition_network(self.network_weights["weights_recog"],
                                      self.network_weights["biases_recog"])

        n_z = self.network_architecture["n_z"]
        eps = tf.compat.v1.random_normal((tf.shape(self.x)[0], n_z), 0, 1, dtype=tf.float32)
        self.z = tf.add(self.z_mean, tf.multiply(tf.sqrt(tf.exp(self.z_log_sigma_sq)), eps))
        self.sigma = tf.exp(self.z_log_sigma_sq)

        self.x_reconstr_mean = self._generator_network(self.z, self.network_weights["weights_gener"])
        print(self.x_reconstr_mean)

    def _initialize_weights(self, n_hidden_recog_1, n_hidden_recog_2,
                            n_hidden_gener_1, n_input, n_z):
        all_weights = dict()
        all_weights['weights_recog'] = {
            'h1': tf.compat.v1.get_variable('h1', [n_input, n_hidden_recog_1]),
            'h2': tf.compat.v1.get_variable('h2', [n_hidden_recog_1, n_hidden_recog_2]),
            'out_mean': tf.compat.v1.get_variable('out_mean', [n_hidden_recog_2, n_z]),
            'out_log_sigma': tf.compat.v1.get_variable('out_log_sigma', [n_hidden_recog_2, n_z])
        }
        all_weights['biases_recog'] = {
            'b1': tf.Variable(tf.zeros([n_hidden_recog_1], dtype=tf.float32)),
            'b2': tf.Variable(tf.zeros([n_hidden_recog_2], dtype=tf.float32)),
            'out_mean': tf.Variable(tf.zeros([n_z], dtype=tf.float32)),
            'out_log_sigma': tf.Variable(tf.zeros([n_z], dtype=tf.float32))
        }
        all_weights['weights_gener'] = {
            'h2': tf.Variable(xavier_init(n_z, n_hidden_gener_1))
        }
        return all_weights

    def _recognition_network(self, weights, biases):
        #Encoder
        layer_1 = self.transfer_fct(tf.add(tf.matmul(self.x, weights['h1']), biases['b1']))
        if self.use_batch_norm:
            layer_1 = tf.keras.layers.BatchNormalization()(layer_1)

        layer_2 = self.transfer_fct(tf.add(tf.matmul(layer_1, weights['h2']), biases['b2']))
        if self.use_batch_norm:
            layer_2 = tf.keras.layers.BatchNormalization()(layer_2)

        layer_do = tf.nn.dropout(layer_2, self.keep_prob)

        z_mean = tf.add(tf.matmul(layer_do, weights['out_mean']), biases['out_mean'])
        z_log_sigma_sq = tf.add(tf.matmul(layer_do, weights['out_log_sigma']), biases['out_log_sigma'])

        if self.use_batch_norm:
            z_mean = tf.keras.layers.BatchNormalization()(z_mean)
            z_log_sigma_sq = tf.keras.layers.BatchNormalization()(z_log_sigma_sq)

        return z_mean, z_log_sigma_sq

    def _generator_network(self, z, weights):
        """
        Decoder that reconstructs input from latent topic distribution.
        
        - Continuous mode: Projects topic distribution to semantic embedding space (MSE target)
        - BoW mode: Projects to vocabulary space with softmax (probability distribution over words)
        """
        if self.input_type == 'continuous':
            # z is topic distribution, decoder matrix maps topics to embedding space
            z_do = tf.nn.dropout(tf.nn.softmax(z), self.keep_prob)  # Topic proportions: [batch, K]
            x_reconstr_mean = tf.matmul(z_do, weights['h2'])  # Project to embedding space: [batch, embed_dim]
            if self.use_batch_norm:
                x_reconstr_mean = tf.keras.layers.BatchNormalization()(x_reconstr_mean)
            # Output continuous embeddings directly (reconstruction target is semantic embedding)
            return x_reconstr_mean
        else:
            # Discrete (BoW): Apply softmax to both z and final output to get word probability distribution
            z_do = tf.nn.dropout(tf.nn.softmax(z), self.keep_prob)  # Topic proportions: [batch, K]
            x_reconstr_mean = tf.add(tf.matmul(z_do, weights['h2']), 0.0)  # [batch, vocab_size]
            if self.use_batch_norm:
                x_reconstr_mean = tf.keras.layers.BatchNormalization()(x_reconstr_mean)
            return tf.nn.softmax(x_reconstr_mean)  # Word distribution: [batch, vocab_size]
            
    def _create_loss_optimizer(self):
        """
        Build loss function and optimizer for RAVEN-MAX.
        
        Total Loss = ELBO + lambda_div * DiversityPenalty + mi_weight * MutualInfoLoss
        
        where:
            ELBO = alpha * ReconstructionLoss + beta * kl_anneal * KLLoss
        
        This combines:
          - ProdLDA: Discrete topic modeling with Logistic-Normal prior
          - RL-for-Topic-Models: Weighted ELBO for flexible recon/KL tradeoff
          - NeuroMax: Topic diversity penalty + semantic MI alignment
        """
        eps = 1e-8  # Numerical stability constant
        # === RECONSTRUCTION LOSS ===
        # Measures how well the VAE reconstructs input from the latent topic representation
        if self.input_type == 'continuous':
            # MSE reconstruction for semantic embeddings (SBERT, etc.)
            reconstr_loss = 0.5 * tf.reduce_sum(
                tf.square(self.x - self.x_reconstr_mean), axis=1
            )
            print("[RAVEN-MAX] Using continuous reconstruction loss (MSE)")
        else:
            # Cross-entropy for BoW (discrete): matches ProdLDA baseline
            # x is normalized BoW, x_reconstr_mean is softmax-normalized word probabilities
            x_reconstr_mean_safe = tf.clip_by_value(self.x_reconstr_mean, eps, 1.0)
            reconstr_loss = -tf.reduce_sum(self.x * tf.math.log(x_reconstr_mean_safe), axis=1)
            print("[RAVEN-MAX] Using discrete reconstruction loss (Cross-Entropy for BoW)")

        # === KL DIVERGENCE LOSS ===
        # Regularizes latent topic proportions toward the prior distribution
        # Prevents posterior collapse and ensures interpretable topic distributions
        if self.prior == 'gaussian':
            # Simple Gaussian prior: N(0, I)
            kl_loss = -0.5 * tf.reduce_sum(
                1 + self.z_log_sigma_sq - tf.square(self.z_mean) - tf.exp(self.z_log_sigma_sq), 1
            )
        else:
            # Logistic-Normal prior (approximates Dirichlet): standard in ProdLDA
            # KL between latent posterior and LogisticNormal prior (computed analytically)
            # The kl_anneal weight is applied during training to gradually enforce this constraint
            sigma_safe = tf.clip_by_value(self.sigma, eps, 1e8)
            var2_safe = tf.clip_by_value(self.var2, eps, 1e8)
            kl_loss = 0.5 * (
                tf.reduce_sum(sigma_safe / var2_safe, axis=1)
                + tf.reduce_sum(tf.square(self.mu2 - self.z_mean) / var2_safe, axis=1)
                - self.h_dim
                + tf.reduce_sum(tf.math.log(var2_safe), axis=1)
                - tf.reduce_sum(self.z_log_sigma_sq, axis=1)
            )

        # === TOPIC DIVERSITY PENALTY (NeuroMax) ===
        # Encourages discovered topics to be semantically dissimilar
        # Prevents redundancy by penalizing high cosine similarity between topic word distributions
        # Inspired by NeuroMax's group topic regularization (alternative to optimal transport)
        
        topic_weights = self.network_weights['weights_gener']['h2']  # Decoder matrix: [K, vocab_size] or [K, embed_dim]
        tw_norm = tf.nn.l2_normalize(topic_weights, axis=1)  # Normalize topic vectors to unit length
        gram = tf.matmul(tw_norm, tw_norm, transpose_b=True)  # Compute cosine similarity matrix: [K, K]
        off_diag = gram - tf.linalg.tensor_diag(tf.linalg.diag_part(gram))  # Zero out diagonal (self-similarity)
        # Diversity penalty = mean absolute off-diagonal cosine similarity
        # Lower penalty when topics are orthogonal (dissimilar), higher when similar
        diversity_penalty = tf.reduce_mean(tf.abs(off_diag)) 

        # === MUTUAL INFORMATION REGULARIZATION (NeuroMax) ===
        # Maximizes mutual information between discovered topics and document semantics
        # Ensures topics align with semantic meaning from pretrained language models (SBERT)
        # Uses contrastive InfoNCE loss: encourages positive pairs (same doc) while pushing apart negatives
        
        # KL annealing placeholder (applied during training from run.py)
        # Gradually increases KL weight from 0 → 1 over first 50% of training
        # Prevents posterior collapse while allowing reconstruction learning early on
        self.kl_anneal = tf.compat.v1.placeholder(tf.float32, shape=(), name="kl_anneal")

        # MI weight placeholder with default 0.0 (disabled by default, enabled via run.py)
        # Gradually increases MI weight from 0 → mi_base over first 30% of training
        self.mi_weight = tf.compat.v1.placeholder_with_default(0.0, shape=(), name="mi_weight")
        
        # === Hybrid Model Setup ===
        # Separates reconstruction target from MI target:
        #   - Reconstruction: BoW (n_input = vocab_size) → enables NPMI coherence computation
        #   - MI target: Document embeddings (doc_emb_dim = 384 for SBERT) → semantic alignment
        # This enables both discrete topic evaluation and semantic information maximization
        doc_dim = int(self.doc_emb_dim) if self.doc_emb_dim is not None else int(self.network_architecture["n_input"])

        self.doc_emb = tf.compat.v1.placeholder(
            tf.float32, shape=[None, doc_dim], name="doc_emb"
        )

        # === InfoNCE Contrastive Loss (Mutual Information Maximization) ===
        # Aligns topic proportions with document embeddings using contrastive learning
        z_mu = self.z_mean  # Topic proportions: [batch, K]
        
        # Project both topic and document embeddings to common latent space for comparison
        proj_dim = 128
        Wz = tf.compat.v1.get_variable(
            "Wz_proj", shape=[int(z_mu.shape[1]), proj_dim],
            initializer=tf.compat.v1.glorot_uniform_initializer()
        )
        Wh = tf.compat.v1.get_variable(
            "Wh_proj", shape=[doc_dim, proj_dim],
            initializer=tf.compat.v1.glorot_uniform_initializer()
        )

        # L2-normalized projections: [batch, proj_dim]
        z_proj = tf.nn.l2_normalize(tf.matmul(z_mu, Wz), axis=1)  
        h_proj = tf.nn.l2_normalize(tf.matmul(self.doc_emb, Wh), axis=1)

        # InfoNCE similarity matrix and loss
        # Similarity matrix: [batch, batch] - measures alignment between topics and documents
        tau = 0.07  # Temperature parameter (standard in contrastive learning, controls sharpness)
        sim_matrix = tf.matmul(z_proj, h_proj, transpose_b=True)  # Batch cosine similarities
        logits = sim_matrix / tau  # Scale by temperature
        labels = tf.range(tf.shape(logits)[0])  # Positive pairs are on the diagonal (same document)
        mi_info_nce = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=labels, logits=logits
        )
        mi_loss = tf.reduce_mean(mi_info_nce)  # Lower is better (higher MI)

        # === TOTAL COST FUNCTION ===
        # Multi-objective loss combining reconstruction, regularization, and semantic alignment:
        #
        # total_cost = ELBO + lambda_div * diversity_penalty + mi_weight * InfoNCE_MI
        #
        # where ELBO = alpha * recon_loss + beta * kl_anneal * kl_loss
        #
        # Decomposition:
        #   1. ELBO (Evidence Lower Bound):
        #      - Reconstruction term (alpha weight): How well topics explain the text
        #      - KL term (beta weight with kl_anneal): How well posterior matches prior
        #   2. Diversity penalty (lambda_div): Prevents redundant topics
        #   3. MI loss (mi_weight): Aligns topics with semantic embeddings
        #
        # Weighting scheme enables:
        #   - RL-for-Topic control: alpha/beta tradeoff for reconstruction vs. regularization
        #   - NeuroMax: lambda_div for group regularization, mi_weight for semantic alignment
        #   - Annealing: kl_anneal and mi_weight gradually introduce constraints during training

        elbo = tf.reduce_mean(
            self.alpha * reconstr_loss + self.beta * self.kl_anneal * kl_loss
        )
        self.cost = elbo  # Plain ELBO for logging/monitoring
        self.total_cost = (
            self.cost
            + (self.lambda_div * diversity_penalty)
            + (self.mi_weight * mi_loss)
        )
        # === OPTIMIZER ===
        # Adam with gradient clipping for stable training
        # Clipping prevents exploding gradients which can destabilize VAE training
        optimizer = tf.compat.v1.train.AdamOptimizer(
            learning_rate=self.learning_rate, beta1=0.9
        )
        grads_vars = optimizer.compute_gradients(self.total_cost)
        grads, vars_ = zip(*grads_vars)
        # Replace NaN/Inf gradients with zeros (numerical stability)
        safe_grads = [tf.where(tf.math.is_finite(g), g, tf.zeros_like(g)) for g in grads]
        # Clip global norm to prevent exploding gradients
        clipped_grads, _ = tf.clip_by_global_norm(safe_grads, 5.0)
        self.optimizer = optimizer.apply_gradients(zip(clipped_grads, vars_))

    def partial_fit(self, X, keep_prob=1.0, doc_emb=None, mi_weight=0.0, kl_anneal_val=1.0):
        """
        Perform one training step on a minibatch.
        
        Args:
            X: BoW input (batch_size, vocab_size) - normalized word counts
            keep_prob: Dropout keep probability (default 1.0 = no dropout)
            doc_emb: Document embeddings (batch_size, doc_emb_dim) - optional, for MI loss
            mi_weight: Current MI loss weight (gradually increased during training)
            kl_anneal_val: Current KL annealing weight (gradually increased during training)
        
        Returns:
            cost: ELBO loss for this minibatch
            emb: Current topic-word embedding matrix (K, vocab_size)
        """
        X_norm = self._normalize_input(X)
        # If doc_emb is not provided, use zeros (for pure BoW training) to keep tensor shapes valid
        if doc_emb is None:
            doc_emb = np.zeros((X_norm.shape[0], self.network_architecture["n_input"]), dtype=np.float32)

        opt, cost, emb = self.sess.run(
            (self.optimizer, self.cost, self.network_weights['weights_gener']['h2']),
            feed_dict={
                self.x: X_norm,
                self.doc_emb: doc_emb,
                self.mi_weight: float(mi_weight),
                self.keep_prob: keep_prob,
                self.kl_anneal: float(kl_anneal_val),
            }
        )
        return cost, emb
    def _normalize_input(self, X):
        """Normalize BoW input: clip values and row-normalize to unit sum."""
        X = np.clip(X, 0, 500)  # Clip to prevent extreme values
        row_sums = np.maximum(1.0, X.sum(axis=1, keepdims=True))  # Avoid division by zero
        return X / row_sums  # Normalize each document to sum to 1 (probability distribution)

    def test(self, X):
        """
        Compute reconstruction loss on a single document (inference/evaluation).
        
        Args:
            X: Single BoW document (1D array of word counts)
        
        Returns:
            cost: Reconstruction loss (ELBO) for this document
        """
        X_raw = np.clip(X, 0, 500)
        cost = self.sess.run(
            self.cost,
            feed_dict={
                self.x: np.expand_dims(X_raw, axis=0),  # Add batch dimension
                self.keep_prob: 1.0,  # No dropout at test time
                self.kl_anneal: 1.0  # Full KL weight for final evaluation
            }
        )
        return cost
