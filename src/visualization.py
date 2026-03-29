import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np

def create_advanced_plot(db_vectors, db_labels, query_vector=None):
    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    plt.subplots_adjust(bottom=0.15, left=0.15)
    
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('#f8f9fa')
    ax.grid(True, linestyle=':', alpha=0.6)

    if len(db_vectors) < 3:
        ax.text(0.5, 0.5, "Not enough data", ha='center')
        return fig

    pca = PCA(n_components=2)
    db_coords = pca.fit_transform(db_vectors)
    
    # Plot DB points
    ax.scatter(db_coords[:, 0], db_coords[:, 1], c='#3498db', alpha=0.7, edgecolors='w', s=60, label='Database')

    # Plot Query
    if query_vector is not None:
        q_coords = pca.transform([query_vector])
        ax.scatter(q_coords[:, 0], q_coords[:, 1], c='#e74c3c', s=200, marker='*', edgecolors='k', label='Query', zorder=10)

    ax.set_title("PCA Projection", fontsize=10, fontweight='bold')
    ax.legend(fontsize=8)
    return fig