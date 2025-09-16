#!/usr/bin/env python3
"""
Example usage of the ClusterAnalyzer for different types of text data.
"""

from cluster_analyzer import ClusterAnalyzer
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def example_board_member_analysis():
    """
    Example: Analyzing board member profiles or descriptions
    """
    print("=" * 60)
    print("EXAMPLE: Board Member Profile Analysis")
    print("=" * 60)
    
    # Sample board member descriptions
    board_member_texts = [
        "Experienced CEO with 20+ years in technology sector, expertise in scaling startups",
        "Former investment banker with deep knowledge of financial markets and M&A",
        "Healthcare executive with background in pharmaceutical research and development",
        "Technology entrepreneur who founded and sold multiple software companies",
        "Legal expert specializing in corporate law and regulatory compliance",
        "Marketing executive with experience in consumer goods and brand management",
        "Operations leader with expertise in supply chain and manufacturing",
        "Finance professional with CPA and experience in public accounting",
        "Human resources executive with focus on talent acquisition and development",
        "Sales leader with track record in enterprise software and B2B markets",
        "Product management expert with experience in mobile applications",
        "Data scientist with PhD in machine learning and AI research",
        "Cybersecurity expert with background in information security",
        "Sustainability consultant with expertise in environmental policy",
        "International business executive with experience in emerging markets"
    ]
    
    try:
        analyzer = ClusterAnalyzer()
        
        results = analyzer.analyze_clusters(
            texts=board_member_texts,
            n_clusters=None,  # Let it find optimal number
            find_optimal=True,
            visualize=True,
            save_results=True,
            output_dir="board_member_results"
        )
        
        print("\nBoard member clustering completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have set your OPENAI_API_KEY environment variable.")


def example_product_descriptions():
    """
    Example: Clustering product descriptions
    """
    print("\n" + "=" * 60)
    print("EXAMPLE: Product Description Clustering")
    print("=" * 60)
    
    product_texts = [
        "Wireless Bluetooth headphones with noise cancellation",
        "Smartphone with 5G connectivity and advanced camera system",
        "Laptop computer with high-performance processor and graphics",
        "Fitness tracker with heart rate monitoring and GPS",
        "Smart home speaker with voice assistant integration",
        "Gaming console with 4K graphics and online multiplayer",
        "Tablet computer with touch screen and stylus support",
        "Smartwatch with health tracking and notification features",
        "Wireless charging pad for mobile devices",
        "Bluetooth speaker with waterproof design",
        "Action camera for outdoor sports and adventures",
        "VR headset for immersive gaming experiences",
        "Drone with 4K camera and autonomous flight modes",
        "Smart thermostat for home temperature control",
        "Robot vacuum cleaner with mapping technology"
    ]
    
    try:
        analyzer = ClusterAnalyzer(
            transformer_model="all-MiniLM-L6-v2",  # Faster model for demo
            openai_model="gpt-3.5-turbo"
        )
        
        results = analyzer.analyze_clusters(
            texts=product_texts,
            n_clusters=4,  # Fixed number of clusters
            find_optimal=False,
            visualize=True,
            save_results=True,
            output_dir="product_results"
        )
        
        print("\nProduct clustering completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")


def example_custom_data():
    """
    Example: Using your own text data
    """
    print("\n" + "=" * 60)
    print("EXAMPLE: Custom Text Data")
    print("=" * 60)
    
    # Replace this with your own text data
    custom_texts = [
        "Your text data here...",
        "More text data...",
        # Add as many texts as you want to analyze
    ]
    
    if len(custom_texts) < 3:
        print("Please add your own text data to the custom_texts list in this function.")
        return
    
    try:
        analyzer = ClusterAnalyzer()
        
        results = analyzer.analyze_clusters(
            texts=custom_texts,
            n_clusters=None,
            find_optimal=True,
            visualize=True,
            save_results=True,
            output_dir="custom_results"
        )
        
        print("\nCustom data clustering completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")


def main():
    """
    Run all examples
    """
    print("K-means Clustering with Transformer Embeddings - Examples")
    print("=" * 60)
    
    # Check if OpenAI API key is set
    if not os.getenv("OPENAI_API_KEY"):
        print("WARNING: OPENAI_API_KEY environment variable not set.")
        print("Please set it to run the examples:")
        print("export OPENAI_API_KEY='your-api-key-here'")
        print("\nYou can still run the clustering without LLM naming by modifying the code.")
        return
    
    # Run examples
    example_board_member_analysis()
    example_product_descriptions()
    example_custom_data()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("Check the generated result directories for outputs.")


if __name__ == "__main__":
    main()
