#!/usr/bin/env python3
"""
Board Member Criteria Clustering Analysis

This script analyzes board member criteria to group them into a more manageable
number of categories using K-means clustering with transformer embeddings.
"""

import os
import pandas as pd
from dotenv import load_dotenv
from cluster_analyzer import ClusterAnalyzer
from config import *

# Load environment variables from .env file
load_dotenv()


def get_board_criteria():
    """
    Returns the board member criteria data provided by the user.
    """
    criteria_data = [
        # Affiliations and Access
        "Corporate Affiliation",
        "Government Affiliation", 
        "Universities Affiliation",
        "Other Boards",
        "Education",
        "Nat'l/Int'l Organizations",
        "Museums/Public Outreach Institutions",
        "Legislative",
        "Foundations",
        
        # Strengths
        "Financial Management",
        "Legal",
        "Fundraising",
        "Grants and Contracts",
        "Data/trend Analysis & Forecasting",
        "Public Relations",
        "Marketing",
        "Graphic Design/Materials/Media Creation",
        "Education/Child Development",
        "Civic or Chamber of Commerce leadership",
        
        # Diversity & Constituency
        "Former Botball Student",
        "Current/Former Botball Educator",
        "Overall Board Diversity",
        
        # Character
        "Strategic Thinking",
        "Subject Matter / Industry Experience (Education, Engineering, Robotics, etc)",
        "Committment / Passion for the Work We Do",
        "Willingness to Devote Time + Availability",
        "Integrity & Ethics",
        "Communication & Collaboration Skills",
        "Financial Literacy",
        "Knowledge of Governance"
    ]
    
    return criteria_data


def get_original_categories():
    """
    Returns the original category groupings for reference.
    """
    categories = {
        "Affiliations and Access": [
            "Corporate Affiliation",
            "Government Affiliation", 
            "Universities Affiliation",
            "Other Boards",
            "Education",
            "Nat'l/Int'l Organizations",
            "Museums/Public Outreach Institutions",
            "Legislative",
            "Foundations"
        ],
        "Strengths": [
            "Financial Management",
            "Legal",
            "Fundraising",
            "Grants and Contracts",
            "Data/trend Analysis & Forecasting",
            "Public Relations",
            "Marketing",
            "Graphic Design/Materials/Media Creation",
            "Education/Child Development",
            "Civic or Chamber of Commerce leadership"
        ],
        "Diversity & Constituency": [
            "Former Botball Student",
            "Current/Former Botball Educator",
            "Overall Board Diversity"
        ],
        "Character": [
            "Strategic Thinking",
            "Subject Matter / Industry Experience (Education, Engineering, Robotics, etc)",
            "Committment / Passion for the Work We Do",
            "Willingness to Devote Time + Availability",
            "Integrity & Ethics",
            "Communication & Collaboration Skills",
            "Financial Literacy",
            "Knowledge of Governance"
        ]
    }
    return categories


def analyze_board_criteria():
    """
    Perform clustering analysis on board member criteria.
    """
    print("🎯 Board Member Criteria Clustering Analysis")
    print("=" * 60)
    
    # Get the criteria data
    criteria = get_board_criteria()
    original_categories = get_original_categories()
    
    print(f"📊 Analyzing {len(criteria)} board member criteria...")
    print(f"📋 Original categories: {len(original_categories)}")
    print(f"🎯 Target clusters: {DEFAULT_CLUSTERS}")
    
    # Display original categories for reference
    print("\n📚 Original Category Structure:")
    for category, items in original_categories.items():
        print(f"  {category}: {len(items)} items")
        for item in items:
            print(f"    - {item}")
    
    try:
        # Initialize the analyzer with configured provider
        llm_provider = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)
        analyzer = ClusterAnalyzer(llm_provider=llm_provider)
        
        # Perform clustering analysis
        results = analyzer.analyze_clusters(
            texts=criteria,
            n_clusters=DEFAULT_CLUSTERS,  # Use the configured default
            find_optimal=False,  # Use fixed number for consistency
            visualize=True,
            save_results=True,
            output_dir="board_criteria_results"
        )
        
        print("\n✅ Analysis completed successfully!")
        print(f"📁 Results saved in: board_criteria_results/")
        print(f"📈 Silhouette score: {results.silhouette_score:.3f}")
        
        # Display detailed cluster results
        print("\n📋 New Clustered Categories:")
        unique_clusters = sorted(set(results.cluster_assignments))
        
        for i, cluster_id in enumerate(unique_clusters):
            cluster_mask = results.cluster_assignments == cluster_id
            cluster_items = [results.labels[j] for j in range(len(results.labels)) if cluster_mask[j]]
            cluster_name = results.cluster_names[i] if i < len(results.cluster_names) else f"Cluster {cluster_id}"
            cluster_desc = results.cluster_descriptions[i] if i < len(results.cluster_descriptions) else "No description available"
            
            print(f"\n  🏷️  {cluster_name} ({len(cluster_items)} items):")
            print(f"    📝 {cluster_desc}")
            for item in cluster_items:
                print(f"    - {item}")
        
        # Create comparison with original categories
        print("\n📊 Comparison with Original Categories:")
        create_category_comparison(results, original_categories)
        
        # Save detailed results
        save_detailed_results(results, original_categories)
        
        return results
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        print("\nTroubleshooting tips:")
        print("1. Make sure you have set your OPENAI_API_KEY environment variable")
        print("2. Check that you have an internet connection")
        print("3. Ensure all dependencies are installed: pip install -r requirements.txt")
        return None


def create_category_comparison(results, original_categories):
    """
    Create a comparison between original categories and new clusters.
    """
    print("\n" + "="*80)
    print("CATEGORY MAPPING COMPARISON")
    print("="*80)
    
    # Create a mapping from criteria to original category
    criteria_to_original = {}
    for category, items in original_categories.items():
        for item in items:
            criteria_to_original[item] = category
    
    # Analyze each new cluster
    unique_clusters = sorted(set(results.cluster_assignments))
    
    for i, cluster_id in enumerate(unique_clusters):
        cluster_mask = results.cluster_assignments == cluster_id
        cluster_items = [results.labels[j] for j in range(len(results.labels)) if cluster_mask[j]]
        cluster_name = results.cluster_names[i] if i < len(results.cluster_names) else f"Cluster {cluster_id}"
        
        print(f"\n🏷️  {cluster_name}:")
        
        # Count items from each original category
        original_counts = {}
        for item in cluster_items:
            original_cat = criteria_to_original.get(item, "Unknown")
            original_counts[original_cat] = original_counts.get(original_cat, 0) + 1
        
        # Display breakdown
        for orig_cat, count in sorted(original_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(cluster_items)) * 100
            print(f"  📂 {orig_cat}: {count}/{len(cluster_items)} items ({percentage:.1f}%)")


def save_detailed_results(results, original_categories):
    """
    Save detailed results including category mappings.
    """
    import json
    
    # Create detailed results
    detailed_results = {
        "summary": {
            "total_criteria": len(results.labels),
            "number_of_clusters": len(set(results.cluster_assignments)),
            "silhouette_score": results.silhouette_score,
            "transformer_model": DEFAULT_TRANSFORMER_MODEL,
            "llm_provider": DEFAULT_LLM_PROVIDER
        },
        "clusters": [],
        "original_categories": original_categories,
        "criteria_list": results.labels
    }
    
    # Add cluster details
    unique_clusters = sorted(set(results.cluster_assignments))
    for i, cluster_id in enumerate(unique_clusters):
        cluster_mask = results.cluster_assignments == cluster_id
        cluster_items = [results.labels[j] for j in range(len(results.labels)) if cluster_mask[j]]
        cluster_name = results.cluster_names[i] if i < len(results.cluster_names) else f"Cluster {cluster_id}"
        
        cluster_desc = results.cluster_descriptions[i] if i < len(results.cluster_descriptions) else "No description available"
        
        cluster_info = {
            "cluster_id": int(cluster_id),
            "cluster_name": cluster_name,
            "cluster_description": cluster_desc,
            "items": cluster_items,
            "item_count": len(cluster_items)
        }
        detailed_results["clusters"].append(cluster_info)
    
    # Save to file
    output_path = "board_criteria_results/detailed_analysis.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(detailed_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Detailed results saved to: {output_path}")


def main():
    """
    Main function to run the board criteria analysis.
    """
    # Check for required API key based on configured provider
    llm_provider = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).lower()
    
    if llm_provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            print("❌ OpenAI API key not found!")
            print("Please set your OpenAI API key:")
            print("export OPENAI_API_KEY='your-api-key-here'")
            print("\nYou can get an API key from: https://platform.openai.com/api-keys")
            return
    elif llm_provider == "gemini":
        if not os.getenv("GEMINI_API_KEY"):
            print("❌ Gemini API key not found!")
            print("Please set your Gemini API key:")
            print("export GEMINI_API_KEY='your-gemini-key-here'")
            print("\nYou can get a FREE API key from: https://makersuite.google.com/app/apikey")
            print("Run: python setup_gemini.py for help")
            return
    else:
        print(f"❌ Unsupported LLM provider: {llm_provider}")
        print("Supported providers: 'openai', 'gemini'")
        return
    
    # Run the analysis
    results = analyze_board_criteria()
    
    if results:
        print("\n🎉 Board criteria clustering analysis completed!")
        print("📁 Check the 'board_criteria_results' directory for:")
        print("  - clustering_results.json (basic results)")
        print("  - detailed_analysis.json (comprehensive analysis)")
        print("  - cluster_visualization.png (visual representation)")
        
        print(f"\n💡 The {len(results.labels)} criteria have been grouped into {len(set(results.cluster_assignments))} manageable categories.")
        print("This should make it easier to evaluate board member candidates!")


if __name__ == "__main__":
    main()
