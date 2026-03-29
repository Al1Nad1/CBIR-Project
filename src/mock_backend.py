import os
import shutil
import numpy as np
import threading
import time
from src.engine import FeatureExtractor
from src.clip_engine import ClipEngine
from src.lsh import LSHIndex
from sklearn.metrics.pairwise import cosine_similarity

class MockDatabaseService:
    def __init__(self, image_folder="assets", db_file="vector_database.npz"):
        self.resnet_engine = FeatureExtractor()
        self.clip_engine = ClipEngine()
        self.image_folder = image_folder
        self.db_file = db_file
        
        # Concurrency Lock 
        self.db_lock = threading.Lock()
        
        self.resnet_vectors = []
        self.clip_vectors =[]
        self.db_paths = []
        self.db_ids =[]
        
        self.lsh_resnet = LSHIndex(vector_dim=512, num_tables=5, hash_size=8)
        self.lsh_clip = LSHIndex(vector_dim=512, num_tables=5, hash_size=8)
        
        if not os.path.exists(image_folder):
            os.makedirs(image_folder)
            
        self._load_or_index_images()

    def _load_or_index_images(self):
        with self.db_lock:  # Lock during initialization
            loaded_ids = set()

            if os.path.exists(self.db_file):
                data = np.load(self.db_file, allow_pickle=True)
                self.resnet_vectors = list(data['resnet'])
                self.clip_vectors = list(data['clip'])
                self.db_paths = list(data['paths'])
                self.db_ids = list(data['ids'])
                loaded_ids = set(self.db_ids)

            files =[f for f in os.listdir(self.image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            new_files = [f for f in files if f not in loaded_ids]

            if new_files:
                for f in new_files:
                    path = os.path.join(self.image_folder, f)
                    v_res = self.resnet_engine.get_embedding(path)
                    v_clip = self.clip_engine.get_image_embedding(path)
                    
                    if np.count_nonzero(v_res) > 0 and np.count_nonzero(v_clip) > 0:
                        self.resnet_vectors.append(v_res)
                        self.clip_vectors.append(v_clip)
                        self.db_paths.append(path)
                        self.db_ids.append(f)

                self._save_to_disk()

            # Convert to numpy arrays
            if self.resnet_vectors:
                self.resnet_vectors = np.array(self.resnet_vectors)
                self.clip_vectors = np.array(self.clip_vectors)
            else:
                self.resnet_vectors = np.empty((0, 512))
                self.clip_vectors = np.empty((0, 512))

            self._rebuild_lsh()

    def _save_to_disk(self):
        """Helper to save arrays to the .npz file"""
        np.savez(self.db_file, 
                 resnet=np.array(self.resnet_vectors), 
                 clip=np.array(self.clip_vectors), 
                 paths=np.array(self.db_paths), 
                 ids=np.array(self.db_ids))

    def _rebuild_lsh(self):
        """Helper to rebuild LSH buckets when DB size changes"""
        self.lsh_resnet = LSHIndex(vector_dim=512, num_tables=5, hash_size=8)
        self.lsh_clip = LSHIndex(vector_dim=512, num_tables=5, hash_size=8)
        for i in range(len(self.db_ids)):
            self.lsh_resnet.insert(i, self.resnet_vectors[i])
            self.lsh_clip.insert(i, self.clip_vectors[i])

    # ==========================================
    # CRUD OPERATIONS (Create & Delete)
    # ==========================================

    def add_image(self, source_path):
        """CREATE: Adds a new image to the database securely."""
        filename = os.path.basename(source_path)
        dest_path = os.path.join(self.image_folder, filename)
        
        # Don't add if it already exists
        if filename in self.db_ids:
            raise ValueError("Image already exists in the database.")

        # Extract features BEFORE locking the database (to prevent UI freezing)
        v_res = self.resnet_engine.get_embedding(source_path)
        v_clip = self.clip_engine.get_image_embedding(source_path)
        
        if np.count_nonzero(v_res) == 0 or np.count_nonzero(v_clip) == 0:
            raise ValueError("Failed to extract features from this image.")

        # ATOMIC WRITE: Lock the DB while modifying
        with self.db_lock:
            shutil.copy(source_path, dest_path)
            
            # Convert arrays back to lists to append, then back to numpy arrays
            r_list = list(self.resnet_vectors)
            c_list = list(self.clip_vectors)
            
            r_list.append(v_res)
            c_list.append(v_clip)
            self.db_paths.append(dest_path)
            self.db_ids.append(filename)
            
            self.resnet_vectors = np.array(r_list)
            self.clip_vectors = np.array(c_list)
            
            self._save_to_disk()
            
            # Add to LSH
            new_idx = len(self.db_ids) - 1
            self.lsh_resnet.insert(new_idx, v_res)
            self.lsh_clip.insert(new_idx, v_clip)

    def delete_image(self, image_id):
        """DELETE: Removes an image from vectors, LSH, and disk."""
        with self.db_lock:
            if image_id not in self.db_ids:
                return
                
            idx = self.db_ids.index(image_id)
            path_to_delete = self.db_paths[idx]
            
            # Remove from arrays
            self.db_ids.pop(idx)
            self.db_paths.pop(idx)
            self.resnet_vectors = np.delete(self.resnet_vectors, idx, axis=0)
            self.clip_vectors = np.delete(self.clip_vectors, idx, axis=0)
            
            # Delete physical file
            if os.path.exists(path_to_delete):
                os.remove(path_to_delete)
                
            self._save_to_disk()
            # Deleting shifts indices, so we must rebuild the LSH hash tables
            self._rebuild_lsh()

    # ==========================================
    # SEARCH OPERATION (Read)
    # ==========================================
    def search(self, query_vector: np.ndarray, mode="resnet", top_k=6, use_lsh=True, metric="cosine"):
        start = time.time()
        
        # Prevent searching while a deletion is happening
        with self.db_lock:
            target_vectors = self.clip_vectors if mode == "clip" else self.resnet_vectors
            lsh_index = self.lsh_clip if mode == "clip" else self.lsh_resnet
            
            if len(target_vectors) == 0:
                return[], 0.0

            if use_lsh:
                candidate_indices = lsh_index.query(query_vector)
                if len(candidate_indices) == 0:
                    candidate_indices = list(range(len(target_vectors)))
                candidate_vectors = target_vectors[candidate_indices]
            else:
                candidate_indices = list(range(len(target_vectors)))
                candidate_vectors = target_vectors

            if metric == "euclidean":
                scores = np.linalg.norm(candidate_vectors - query_vector, axis=1)
                best_local_indices = np.argsort(scores)[:top_k]
            else:
                scores = cosine_similarity([query_vector], candidate_vectors)[0]
                best_local_indices = np.argsort(scores)[::-1][:top_k]

            top_indices = [candidate_indices[i] for i in best_local_indices]
            final_scores = [scores[i] for i in best_local_indices]

            results =[]
            for i, idx in enumerate(top_indices):
                results.append({
                    "path": self.db_paths[idx],
                    "score": float(final_scores[i]),
                    "id": self.db_ids[idx],
                    "metric": metric
                })
                
        return results, time.time() - start

    def get_all_data(self, mode="resnet"):
        with self.db_lock:
            if mode == "clip":
                return self.clip_vectors, self.db_ids
            return self.resnet_vectors, self.db_ids