import numpy as np
from collections import defaultdict

class LSHIndex:
    def __init__(self, vector_dim=512, num_tables=5, hash_size=8):
        """
        vector_dim: The dimension of our embedding (512 for ResNet/CLIP).
        num_tables: Number of hash tables (L). More tables = higher accuracy (Recall).
        hash_size: Length of the hash code (K). Number of hyperplanes dividing the space.
        """
        self.vector_dim = vector_dim
        self.num_tables = num_tables
        self.hash_size = hash_size
        
        # Generate Random Hyperplanes (Normal Distribution)
        # Shape: (num_tables, hash_size, vector_dim)
        np.random.seed(42) # Ensure reproducibility
        self.hyperplanes = np.random.randn(num_tables, hash_size, vector_dim)
        
        # Hash Tables: A list of dictionaries mapping (hash_code -> list of Vector IDs)
        self.tables = [defaultdict(list) for _ in range(num_tables)]
        
    def _get_hash(self, vector):
        """Calculates the binary hash strings for a given vector across all tables"""
        hashes =[]
        for i in range(self.num_tables):
            # Dot product of the vector against the random hyperplanes
            projections = np.dot(self.hyperplanes[i], vector)
            # Convert to binary string: 1 if positive, 0 if negative
            hash_key = "".join(['1' if p > 0 else '0' for p in projections])
            hashes.append(hash_key)
        return hashes

    def insert(self, vec_id, vector):
        """Hashes the vector and puts its ID into the corresponding buckets"""
        hashes = self._get_hash(vector)
        for i in range(self.num_tables):
            self.tables[i][hashes[i]].append(vec_id)

    def query(self, vector):
        """Finds all vector IDs that share the same bucket as the query vector"""
        candidates = set()
        hashes = self._get_hash(vector)
        
        for i in range(self.num_tables):
            # Get the bucket from the i-th table
            bucket = self.tables[i].get(hashes[i],[])
            candidates.update(bucket)
            
        return list(candidates)