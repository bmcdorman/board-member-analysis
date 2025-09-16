# K-means Clustering with Transformer Embeddings and LLM-based Cluster Naming

This project provides a Python script that performs K-means clustering on text data using transformer embeddings, then uses an LLM to generate meaningful names for the clusters based on their members.

## Features

- **Transformer-based Embeddings**: Uses sentence-transformers to generate high-quality embeddings for text data
- **Automatic Optimal Clustering**: Finds the optimal number of clusters using silhouette analysis
- **LLM-powered Cluster Naming**: Uses OpenAI's GPT models to generate meaningful cluster names
- **Visualization**: Creates PCA-based visualizations of the clustering results
- **Comprehensive Analysis**: Provides detailed clustering metrics and summaries

## Installation

1. Clone or download this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Set up your LLM API key:

**Option A: Google Gemini (RECOMMENDED - Free tier available!):**
```bash
python setup_gemini.py
```

**Option B: OpenAI:**
```bash
python setup_env.py
```

**Option C: Manual setup:**
```bash
cp env_template.txt .env
# Then edit .env and add your API key(s)
```

**Option D: Environment variables:**
```bash
export GEMINI_API_KEY="your-gemini-key-here"  # Free tier!
# OR
export OPENAI_API_KEY="your-openai-key-here"
```

4. Test the installation:

```bash
python test_clustering.py
```

## Usage

### Board Criteria Analysis (Recommended)

For analyzing board member criteria specifically:

```bash
python board_criteria_analysis.py
```

This will:
- Analyze your 30+ board criteria
- Group them into 6 manageable categories (configurable)
- Generate meaningful names for each category
- Create visualizations and detailed reports

### General Usage

```python
from cluster_analyzer import ClusterAnalyzer

# Your text data
texts = [
    "Machine learning algorithms for data analysis",
    "Deep learning neural networks and AI",
    "Natural language processing techniques",
    # ... more texts
]

# Initialize the analyzer
analyzer = ClusterAnalyzer()

# Perform complete analysis
results = analyzer.analyze_clusters(
    texts=texts,
    n_clusters=6,  # Uses your configured default
    find_optimal=False,
    visualize=True,
    save_results=True
)
```

### Advanced Usage

```python
# Custom configuration
analyzer = ClusterAnalyzer(
    transformer_model="all-mpnet-base-v2",  # Different transformer model
    openai_model="gpt-4"  # Use GPT-4 for better naming
)

# Step-by-step analysis
cluster_result = analyzer.perform_clustering(texts, n_clusters=3)
cluster_result.cluster_names = analyzer.generate_cluster_names(cluster_result)
analyzer.visualize_clusters(cluster_result, "my_clusters.png")
analyzer.save_results(cluster_result, "my_results.json")
```

## Configuration Options

### ClusterAnalyzer Parameters

- `transformer_model`: Sentence transformer model to use (default: "all-MiniLM-L6-v2")
- `openai_api_key`: OpenAI API key (can also be set via environment variable)
- `openai_model`: OpenAI model for cluster naming (default: "gpt-3.5-turbo")

### Analysis Parameters

- `n_clusters`: Number of clusters (None for automatic detection)
- `find_optimal`: Whether to automatically find optimal number of clusters
- `visualize`: Whether to create cluster visualization
- `save_results`: Whether to save results to files
- `output_dir`: Directory for output files

## Available Transformer Models

The script supports any model from the [sentence-transformers library](https://www.sbert.net/docs/pretrained_models.html). Popular options include:

- `all-MiniLM-L6-v2`: Fast and efficient (default)
- `all-mpnet-base-v2`: Higher quality embeddings
- `all-distilroberta-v1`: Good balance of speed and quality
- `paraphrase-multilingual-MiniLM-L12-v2`: Multilingual support

## Output Files

When `save_results=True`, the script creates:

- `clustering_results.json`: Complete clustering results with labels, assignments, and names
- `cluster_visualization.png`: PCA visualization of the clusters

## Example Output

```
CLUSTERING ANALYSIS SUMMARY
==================================================
Total texts analyzed: 20
Number of clusters: 5
Silhouette score: 0.456

Cluster names and sizes:
  AI & Machine Learning: 4 items
  Software Development: 5 items
  Data Science: 3 items
  Technology Infrastructure: 4 items
  Business & Management: 4 items
```

## Requirements

- Python 3.7+
- OpenAI API key
- Internet connection (for downloading transformer models)

## Dependencies

- `numpy`: Numerical computations
- `pandas`: Data manipulation
- `scikit-learn`: Machine learning algorithms
- `matplotlib` & `seaborn`: Visualization
- `sentence-transformers`: Text embeddings
- `openai`: LLM integration
- `torch`: PyTorch backend for transformers

## Troubleshooting

### Common Issues

1. **OpenAI API Key Error**: Make sure you've set the `OPENAI_API_KEY` environment variable
2. **Memory Issues**: For large datasets, consider using a smaller transformer model
3. **Slow Performance**: The first run downloads the transformer model, subsequent runs are faster

### Performance Tips

- Use `all-MiniLM-L6-v2` for faster processing
- Limit text length for better performance
- Use `find_optimal=False` to skip silhouette analysis for large datasets

## License

This project is open source and available under the MIT License.
