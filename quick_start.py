#!/usr/bin/env python3
"""
Quick start script for the ClusterAnalyzer.
This script demonstrates the basic usage with sample data.
"""

import os
from dotenv import load_dotenv
from cluster_analyzer import ClusterAnalyzer

# Load environment variables from .env file
load_dotenv()


def main():
    """
    Quick start example with sample data.
    """
    print("🚀 K-means Clustering with Transformer Embeddings - Quick Start")
    print("=" * 70)
    
    # Check for OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OpenAI API key not found!")
        print("Please set your OpenAI API key:")
        print("export OPENAI_API_KEY='your-api-key-here'")
        print("\nYou can get an API key from: https://platform.openai.com/api-keys")
        return
    
    # Sample data - replace with your own text data
    sample_texts = [
        "Machine learning algorithms for data analysis and prediction",
        "Deep learning neural networks for image recognition",
        "Natural language processing for text understanding",
        "Computer vision and object detection systems",
        "Data science and statistical modeling techniques",
        "Python programming for web development",
        "JavaScript and React for frontend applications",
        "Mobile app development for iOS and Android",
        "Database design and SQL optimization",
        "Cloud computing with AWS and Azure services",
        "Cybersecurity and network protection strategies",
        "Blockchain technology and smart contracts",
        "DevOps and continuous integration pipelines",
        "Software testing and quality assurance methods",
        "User experience design and interface development",
        "Project management and agile methodologies",
        "Business intelligence and data analytics",
        "Marketing automation and customer relationship management",
        "Financial modeling and investment analysis",
        "Healthcare technology and medical device development"
    ]
    
    print(f"📊 Analyzing {len(sample_texts)} text samples...")
    print("🔍 This may take a few minutes for the first run (downloading models)...")
    
    try:
        # Initialize the analyzer
        analyzer = ClusterAnalyzer()
        
        # Perform clustering analysis
        results = analyzer.analyze_clusters(
            texts=sample_texts,
            n_clusters=5,  # You can change this or set to None for automatic detection
            find_optimal=False,  # Set to True to automatically find optimal clusters
            visualize=True,
            save_results=True,
            output_dir="quick_start_results"
        )
        
        print("\n✅ Analysis completed successfully!")
        print(f"📁 Results saved in: quick_start_results/")
        print(f"📈 Silhouette score: {results.silhouette_score:.3f}")
        
        # Display cluster summary
        print("\n📋 Cluster Summary:")
        unique_clusters = set(results.cluster_assignments)
        for i, cluster_id in enumerate(sorted(unique_clusters)):
            cluster_size = sum(results.cluster_assignments == cluster_id)
            cluster_name = results.cluster_names[i] if i < len(results.cluster_names) else f"Cluster {cluster_id}"
            print(f"  {cluster_name}: {cluster_size} items")
        
        print("\n🎉 Quick start completed! Check the visualization and results files.")
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        print("\nTroubleshooting tips:")
        print("1. Make sure you have an internet connection (for downloading models)")
        print("2. Check that your OpenAI API key is valid")
        print("3. Ensure you have enough disk space for model downloads")
        print("4. Try running: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
