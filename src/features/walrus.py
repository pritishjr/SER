#feature selection and extraction.
#implementing the walrus optimizer here.
import os
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class WalrusOptimizer:
    def __init__(self, num_agents=20, max_iter=50, dim=1536, alpha=0.99, random_state=42):
        self.num_agents = num_agents
        self.max_iter = max_iter
        self.dim = dim
        self.alpha = alpha # Weights classification error vs. feature reduction
        self.rs = random_state
        np.random.seed(self.rs)
        
        # Initialize continuous positions and velocities
        self.positions = np.random.uniform(-5, 5, (num_agents, dim))
        self.velocities = np.zeros((num_agents, dim))
        
        # Best trackers
        self.p_best_pos = self.positions.copy()
        self.p_best_fitness = np.full(num_agents, float('inf'))
        
        self.g_best_pos = None
        self.g_best_fitness = float('inf')
        self.g_best_mask = None

        # Fitness cache to speed up re-evaluations
        self.fitness_cache = {}

    def sigmoid_transfer(self, x):
        """Maps continuous swarm positions to a probability [0, 1]"""
        # Clip to avoid overflow in exp
        x = np.clip(x, -10, 10)
        return 1 / (1 + np.exp(-x))

    def get_binary_mask(self, pos):
        """Converts probabilities into a discrete 1/0 mask (Bernoulli sampling)"""
        probs = self.sigmoid_transfer(pos)
        return (np.random.rand(self.dim) < probs).astype(int)

    def evaluate_fitness(self, mask, X_train, X_val, y_train, y_val):
        """Fitness function: Heavily penalizes error, lightly penalizes feature count"""
        mask_tuple = tuple(mask)
        if mask_tuple in self.fitness_cache:
            return self.fitness_cache[mask_tuple]

        # If the mask drops all features, it's useless. Assign worst fitness.
        if np.sum(mask) == 0: 
            return 1.0
        
        # Apply the mask to drop redundant features
        X_train_masked = X_train[:, mask == 1]
        X_val_masked = X_val[:, mask == 1]
        
        # Fast proxy evaluation using KNN (could use LogisticRegression for speed)
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X_train_masked, y_train)
        preds = knn.predict(X_val_masked)
        error_rate = 1.0 - accuracy_score(y_val, preds)
        
        # Calculate fitness (Lower is better)
        feature_ratio = np.sum(mask) / self.dim
        fitness = (self.alpha * error_rate) + ((1 - self.alpha) * feature_ratio)
        
        self.fitness_cache[mask_tuple] = fitness
        return fitness

    def optimize(self, X, y):
        print(f"Initializing Swarm: {self.num_agents} Walruses, {self.max_iter} Iterations...")
        # Use stratified split for more robust validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=self.rs, stratify=y
        )
        
        # PSO-style hyperparameters
        w = 0.7   # Inertia
        c1 = 1.5  # Cognitive (personal best)
        c2 = 1.5  # Social (global best)

        for iteration in range(self.max_iter):
            for i in range(self.num_agents):
                # 1. Map walrus position to binary mask
                mask = self.get_binary_mask(self.positions[i])
                
                # 2. Evaluate fitness
                fitness = self.evaluate_fitness(mask, X_train, X_val, y_train, y_val)
                
                # 3. Update personal best
                if fitness < self.p_best_fitness[i]:
                    self.p_best_fitness[i] = fitness
                    self.p_best_pos[i] = self.positions[i].copy()
                
                # 4. Update global best
                if fitness < self.g_best_fitness:
                    self.g_best_fitness = fitness
                    self.g_best_pos = self.positions[i].copy()
                    self.g_best_mask = mask.copy()
                    
            # 5. Swarm Movement: Updated to follow PSO-like logic for better convergence
            for i in range(self.num_agents):
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                
                # Update velocity
                self.velocities[i] = (w * self.velocities[i] + 
                                     c1 * r1 * (self.p_best_pos[i] - self.positions[i]) + 
                                     c2 * r2 * (self.g_best_pos - self.positions[i]))
                
                # Update position and clip to bounds
                self.positions[i] = np.clip(self.positions[i] + self.velocities[i], -10, 10)
                
            print(f"Iter [{iteration+1}/{self.max_iter}] | Best Fitness: {self.g_best_fitness:.4f} | Features Kept: {np.sum(self.g_best_mask)}/{self.dim}")
            
        return self.g_best_mask

if __name__ == "__main__":
    # --- PHASE 3: LOAD EXTRACTED EMBEDDINGS (Extracted in Phase 2) ---
    train_embeddings_path = './data/interim/train_embeddings.npy'
    train_labels_path = './data/interim/train_labels.npy'
    
    if os.path.exists(train_embeddings_path) and os.path.exists(train_labels_path):
        print(f"Loading extracted features from {train_embeddings_path}...")
        X_embeddings = np.load(train_embeddings_path)
        y_labels = np.load(train_labels_path)
    else:
        print("Extracted features not found! Using dummy data for testing...")
        num_samples = 500
        X_embeddings = np.random.randn(num_samples, 1536)
        y_labels = np.random.randint(0, 8, num_samples)

    # Run the Optimizer
    wo = WalrusOptimizer(num_agents=20, max_iter=50, dim=1536, alpha=0.99)
    optimal_mask = wo.optimize(X_embeddings, y_labels)

    # Save the output for Phase 4
    np.save('optimal_wo_mask.npy', optimal_mask)
    print("\nOptimization Complete!")
    print(f"Optimal mask saved to 'optimal_wo_mask.npy'. Total active features: {np.sum(optimal_mask)}")
    
    