#!/usr/bin/env python3
"""
Test script for the board criteria clustering analysis.
This script runs a quick test without requiring OpenAI API key.
"""

import os
import sys
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def test_basic_clustering():
    """
    Test basic clustering functionality without LLM naming.
    """
    print("🧪 Testing Basic Clustering Functionality")
    print("=" * 50)
    
    # Sample board criteria (subset for testing)
    test_criteria = [
        "Corporate Affiliation",
        "Government Affiliation", 
        "Universities Affiliation",
        "Financial Management",
        "Legal",
        "Fundraising",
        "Strategic Thinking",
        "Subject Matter Experience",
        "Communication Skills",
        "Financial Literacy"
    ]
    
    print(f"📊 Testing with {len(test_criteria)} criteria...")
    
    try:
        # Test sentence transformer
        print("🔄 Loading sentence transformer model...")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Generate embeddings
        print("🔄 Generating embeddings...")
        embeddings = model.encode(test_criteria)
        print(f"✅ Generated embeddings shape: {embeddings.shape}")
        
        # Test clustering
        print("🔄 Testing K-means clustering...")
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        cluster_assignments = kmeans.fit_predict(embeddings)
        
        # Calculate silhouette score
        silhouette_avg = silhouette_score(embeddings, cluster_assignments)
        print(f"✅ Silhouette score: {silhouette_avg:.3f}")
        
        # Display results
        print("\n📋 Test Clustering Results:")
        unique_clusters = sorted(set(cluster_assignments))
        for cluster_id in unique_clusters:
            cluster_items = [test_criteria[i] for i in range(len(test_criteria)) if cluster_assignments[i] == cluster_id]
            print(f"  Cluster {cluster_id}: {len(cluster_items)} items")
            for item in cluster_items:
                print(f"    - {item}")
        
        print("\n✅ Basic clustering test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False


def test_config_import():
    """
    Test that config can be imported properly.
    """
    print("\n🧪 Testing Configuration Import")
    print("=" * 50)
    
    try:
        from config import DEFAULT_CLUSTERS, DEFAULT_TRANSFORMER_MODEL, DEFAULT_OPENAI_MODEL
        print(f"✅ Config imported successfully")
        print(f"  - Default clusters: {DEFAULT_CLUSTERS}")
        print(f"  - Default transformer: {DEFAULT_TRANSFORMER_MODEL}")
        print(f"  - Default OpenAI model: {DEFAULT_OPENAI_MODEL}")
        return True
    except Exception as e:
        print(f"❌ Config import failed: {e}")
        return False


def main():
    """
    Run all tests.
    """
    print("🚀 Board Criteria Clustering - Test Suite")
    print("=" * 60)
    
    # Test config import
    config_ok = test_config_import()
    
    # Test basic clustering
    clustering_ok = test_basic_clustering()
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    print(f"Configuration import: {'✅ PASS' if config_ok else '❌ FAIL'}")
    print(f"Basic clustering: {'✅ PASS' if clustering_ok else '❌ FAIL'}")
    
    if config_ok and clustering_ok:
        print("\n🎉 All tests passed! The clustering system is ready to use.")
        print("\nNext steps:")
        print("1. Set your OpenAI API key: export OPENAI_API_KEY='your-key'")
        print("2. Run: python board_criteria_analysis.py")
    else:
        print("\n❌ Some tests failed. Please check the error messages above.")
        print("Make sure you have installed the requirements: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
