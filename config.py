"""
Configuration file for the ClusterAnalyzer.
Modify these settings to customize the behavior of the clustering analysis.
"""

# Transformer Model Configuration
DEFAULT_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"  # Fast and efficient
# Alternative models:
# "all-mpnet-base-v2" - Higher quality embeddings
# "all-distilroberta-v1" - Good balance of speed and quality
# "paraphrase-multilingual-MiniLM-L12-v2" - Multilingual support

# LLM Configuration
DEFAULT_LLM_PROVIDER = "gemini"  # Options: "openai", "gemini", "claude"
DEFAULT_OPENAI_MODEL = "gpt-3.5-turbo"  # Cost-effective
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"  # Free tier available
DEFAULT_CLAUDE_MODEL = "claude-3-haiku-20240307"  # Fast and cost-effective

# Alternative models:
# OpenAI: "gpt-4", "gpt-4-turbo", "gpt-3.5-turbo"
# Gemini: "gemini-1.5-pro", "gemini-1.5-flash", "gemini-pro-vision"
# Claude: "claude-3-haiku-20240307", "claude-3-sonnet-20240229", "claude-3-opus-20240229"

# Clustering Configuration
DEFAULT_MAX_CLUSTERS = 10  # Maximum number of clusters to test for optimal clustering
DEFAULT_MIN_CLUSTERS = 2   # Minimum number of clusters
DEFAULT_CLUSTERS = 15       # Default number of clusters if not specified

# Visualization Configuration
FIGURE_SIZE = (12, 8)      # Size of the cluster visualization plot
DPI = 300                  # DPI for saved plots
COLOR_PALETTE = "Set3"     # Matplotlib color palette for clusters

# Output Configuration
DEFAULT_OUTPUT_DIR = "results"  # Default directory for output files
SAVE_EMBEDDINGS = False         # Whether to save embeddings to file (can be large)

# Text Processing Configuration
MAX_TEXT_LENGTH = 512      # Maximum text length for processing
MIN_TEXT_LENGTH = 10       # Minimum text length for processing
MAX_CLUSTER_EXAMPLES = 10  # Maximum number of examples to show LLM for naming

# Performance Configuration
BATCH_SIZE = 32           # Batch size for embedding generation
SHOW_PROGRESS_BAR = True  # Whether to show progress bars
N_INIT = 10              # Number of K-means initializations
RANDOM_STATE = 42        # Random state for reproducibility
