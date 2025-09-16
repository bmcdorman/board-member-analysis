#!/usr/bin/env python3
"""
K-means Clustering with Transformer Embeddings and LLM-based Cluster Naming

This script performs K-means clustering on text data using transformer embeddings,
then uses an LLM to generate appropriate names for the clusters based on their members.
"""

import os
import json
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
import openai
from openai import OpenAI
import google.generativeai as genai
from dotenv import load_dotenv
from config import *

# Load environment variables from .env file
load_dotenv()


@dataclass
class ClusterResult:
    """Data class to hold clustering results"""
    labels: List[str]
    cluster_assignments: np.ndarray
    cluster_centers: np.ndarray
    cluster_names: List[str]
    cluster_descriptions: List[str]
    silhouette_score: float
    embeddings: np.ndarray


class ClusterAnalyzer:
    """
    A class to perform K-means clustering on text data using transformer embeddings
    and generate cluster names using an LLM.
    """
    
    def __init__(self, 
                 transformer_model: str = DEFAULT_TRANSFORMER_MODEL,
                 llm_provider: str = DEFAULT_LLM_PROVIDER,
                 openai_api_key: Optional[str] = None,
                 gemini_api_key: Optional[str] = None,
                 openai_model: str = DEFAULT_OPENAI_MODEL,
                 gemini_model: str = DEFAULT_GEMINI_MODEL):
        """
        Initialize the ClusterAnalyzer.
        
        Args:
            transformer_model: Name of the sentence transformer model to use
            llm_provider: LLM provider to use ("openai", "gemini", "claude")
            openai_api_key: OpenAI API key (if None, will try to get from environment)
            gemini_api_key: Gemini API key (if None, will try to get from environment)
            openai_model: OpenAI model to use for cluster naming
            gemini_model: Gemini model to use for cluster naming
        """
        self.transformer_model_name = transformer_model
        self.sentence_transformer = SentenceTransformer(transformer_model)
        
        # Set up LLM provider
        self.llm_provider = llm_provider.lower()
        
        if self.llm_provider == "openai":
            api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass it directly.")
            self.openai_client = OpenAI(api_key=api_key)
            self.openai_model = openai_model
            
        elif self.llm_provider == "gemini":
            api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("Gemini API key is required. Set GEMINI_API_KEY environment variable or pass it directly.")
            genai.configure(api_key=api_key)
            self.gemini_model = gemini_model
            
        else:
            raise ValueError(f"Unsupported LLM provider: {llm_provider}. Supported providers: 'openai', 'gemini'")
        
    def preprocess_text(self, texts: List[str]) -> List[str]:
        """
        Preprocess text data for better clustering.
        
        Args:
            texts: List of text strings to preprocess
            
        Returns:
            List of preprocessed text strings
        """
        processed_texts = []
        for text in texts:
            # Basic preprocessing
            text = text.strip()
            text = ' '.join(text.split())  # Remove extra whitespace
            processed_texts.append(text)
        
        return processed_texts
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for the input texts using the sentence transformer.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            Numpy array of embeddings
        """
        print(f"Generating embeddings for {len(texts)} texts using {self.transformer_model_name}...")
        embeddings = self.sentence_transformer.encode(texts, show_progress_bar=True)
        return embeddings
    
    def find_optimal_clusters(self, embeddings: np.ndarray, max_k: int = 10) -> int:
        """
        Find the optimal number of clusters using silhouette analysis.
        
        Args:
            embeddings: Text embeddings
            max_k: Maximum number of clusters to test
            
        Returns:
            Optimal number of clusters
        """
        print("Finding optimal number of clusters...")
        
        silhouette_scores = []
        k_range = range(DEFAULT_MIN_CLUSTERS, min(max_k + 1, len(embeddings)))
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(embeddings)
            silhouette_avg = silhouette_score(embeddings, cluster_labels)
            silhouette_scores.append(silhouette_avg)
            print(f"k={k}: silhouette score = {silhouette_avg:.3f}")
        
        optimal_k = k_range[np.argmax(silhouette_scores)]
        print(f"Optimal number of clusters: {optimal_k}")
        
        return optimal_k
    
    def perform_clustering(self, 
                          texts: List[str], 
                          n_clusters: Optional[int] = None,
                          find_optimal: bool = True) -> ClusterResult:
        """
        Perform K-means clustering on the input texts.
        
        Args:
            texts: List of text strings to cluster
            n_clusters: Number of clusters (if None, will find optimal)
            find_optimal: Whether to find optimal number of clusters
            
        Returns:
            ClusterResult object containing clustering results
        """
        # Preprocess texts
        processed_texts = self.preprocess_text(texts)
        
        # Generate embeddings
        embeddings = self.generate_embeddings(processed_texts)
        
        # Determine number of clusters
        if n_clusters is None and find_optimal:
            n_clusters = self.find_optimal_clusters(embeddings)
        elif n_clusters is None:
            n_clusters = DEFAULT_CLUSTERS  # Default fallback
        
        # Perform K-means clustering
        print(f"Performing K-means clustering with {n_clusters} clusters...")
        kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=N_INIT)
        cluster_assignments = kmeans.fit_predict(embeddings)
        
        # Calculate silhouette score
        silhouette_avg = silhouette_score(embeddings, cluster_assignments)
        print(f"Silhouette score: {silhouette_avg:.3f}")
        
        return ClusterResult(
            labels=processed_texts,
            cluster_assignments=cluster_assignments,
            cluster_centers=kmeans.cluster_centers_,
            cluster_names=[],  # Will be filled by generate_cluster_names
            cluster_descriptions=[],  # Will be filled by generate_cluster_names
            silhouette_score=silhouette_avg,
            embeddings=embeddings
        )
    
    def generate_cluster_names(self, cluster_result: ClusterResult) -> Tuple[List[str], List[str]]:
        """
        Generate meaningful names and descriptions for clusters using an LLM in a single prompt.
        
        Args:
            cluster_result: ClusterResult object from clustering
            
        Returns:
            Tuple of (cluster_names, cluster_descriptions)
        """
        print("Generating cluster names and descriptions using LLM...")
        
        unique_clusters = np.unique(cluster_result.cluster_assignments)
        
        # Create a single prompt with all clusters
        prompt = self._create_comprehensive_naming_prompt(cluster_result, unique_clusters)
        
        try:
            if self.llm_provider == "openai":
                response = self.openai_client.chat.completions.create(
                    model=self.openai_model,
                    messages=[
                        {"role": "system", "content": "You are an expert at analyzing text data and creating meaningful, descriptive cluster names and descriptions for board member evaluation. Create names that are specific enough for rating someone in that category. Use ONLY single, focused concepts. NEVER combine multiple concepts or use '&' or 'and' in cluster names. Choose the most important theme from each cluster."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=400,
                    temperature=0.3
                )
                response_text = response.choices[0].message.content.strip()
                
            elif self.llm_provider == "gemini":
                model = genai.GenerativeModel(self.gemini_model)
                response = model.generate_content(
                    f"You are an expert at analyzing text data and creating meaningful, descriptive cluster names and descriptions for board member evaluation. Create names that are specific enough for rating someone in that category. Use ONLY single, focused concepts. NEVER combine multiple concepts or use '&' or 'and' in cluster names. Choose the most important theme from each cluster.\n\n{prompt}"
                )
                response_text = response.text.strip()
                
            else:
                raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")
            
            # Parse the response to extract cluster names and descriptions
            cluster_names, cluster_descriptions = self._parse_cluster_names_and_descriptions(response_text, unique_clusters)
            
            # Post-process to fix any remaining bad names
            cluster_names = self._fix_bad_cluster_names(cluster_names, cluster_result, unique_clusters)
            
            # Print results
            for i, cluster_id in enumerate(unique_clusters):
                cluster_name = cluster_names[i] if i < len(cluster_names) else f"Cluster {cluster_id}"
                cluster_desc = cluster_descriptions[i] if i < len(cluster_descriptions) else "No description available"
                print(f"Cluster {cluster_id}: '{cluster_name}'")
                print(f"  Description: {cluster_desc}")
            
            return cluster_names, cluster_descriptions
            
        except Exception as e:
            print(f"Error generating cluster names: {e}")
            return [f"Cluster {i}" for i in unique_clusters], ["No description available" for i in unique_clusters]
    
    def _create_comprehensive_naming_prompt(self, cluster_result: ClusterResult, unique_clusters: np.ndarray) -> str:
        """
        Create a comprehensive prompt for naming all clusters at once.
        
        Args:
            cluster_result: ClusterResult object from clustering
            unique_clusters: Array of unique cluster IDs
            
        Returns:
            Formatted prompt string
        """
        prompt_parts = [
            "You are analyzing board member evaluation criteria that have been grouped into clusters. ",
            "For each cluster below, provide:",
            "1. A descriptive name (2-4 words) that would be useful for rating board member candidates",
            "2. A brief description (1-2 sentences) explaining what this category measures",
            "",
            "CRITICAL RULES:",
            "- Use ONLY single, focused concepts (e.g., 'Financial Expertise', 'Leadership Experience')",
            "- NEVER combine multiple concepts (e.g., 'Dedication Availability' is WRONG)",
            "- NEVER use '&' or 'and' in names",
            "- Choose the MOST IMPORTANT theme from each cluster",
            "- Make names distinct and meaningful for evaluation",
            "- Descriptions should explain what to look for when rating someone in this category",
            "",
            "GOOD examples: 'Financial Expertise', 'Leadership Experience', 'Educational Background'",
            "BAD examples: 'Dedication Availability', 'Skills & Experience', 'Background and Training'",
            "\n"
        ]
        
        for cluster_id in unique_clusters:
            cluster_texts = [
                cluster_result.labels[i] 
                for i in range(len(cluster_result.labels)) 
                if cluster_result.cluster_assignments[i] == cluster_id
            ]
            
            # Limit examples to avoid token limits
            if len(cluster_texts) > MAX_CLUSTER_EXAMPLES:
                cluster_texts = cluster_texts[:MAX_CLUSTER_EXAMPLES]
            
            examples_text = "\n".join([f"  - {text}" for text in cluster_texts])
            
            prompt_parts.append(f"CLUSTER {cluster_id} ({len(cluster_texts)} items):")
            prompt_parts.append(examples_text)
            prompt_parts.append("")
        
        prompt_parts.extend([
            "Provide the cluster names and descriptions in this exact format:",
            "Cluster 0: [name]",
            "Description: [1-2 sentences explaining what this category measures]",
            "",
            "Cluster 1: [name]",
            "Description: [1-2 sentences explaining what this category measures]",
            "",
            "Cluster 2: [name]",
            "Description: [1-2 sentences explaining what this category measures]",
            "",
            "etc."
        ])
        
        return "\n".join(prompt_parts)
    
    def _parse_cluster_names_and_descriptions(self, response_text: str, unique_clusters: np.ndarray) -> Tuple[List[str], List[str]]:
        """
        Parse the LLM response to extract cluster names and descriptions.
        
        Args:
            response_text: Raw response from LLM
            unique_clusters: Array of unique cluster IDs
            
        Returns:
            Tuple of (cluster_names, cluster_descriptions)
        """
        cluster_names = []
        cluster_descriptions = []
        
        # Try to parse the structured response
        for cluster_id in unique_clusters:
            name_pattern = f"Cluster {cluster_id}:"
            desc_pattern = "Description:"
            
            name = f"Cluster {cluster_id}"
            description = "No description available"
            
            # Find the lines with this cluster
            lines = response_text.split('\n')
            for i, line in enumerate(lines):
                if line.strip().startswith(name_pattern):
                    # Extract name
                    name = line.split(':', 1)[1].strip()
                    name = name.replace('"', '').replace("'", '').strip()
                    
                    # Look for description in next few lines
                    for j in range(i+1, min(i+5, len(lines))):
                        if desc_pattern in lines[j]:
                            description = lines[j].split(':', 1)[1].strip()
                            break
                    break
            
            cluster_names.append(name)
            cluster_descriptions.append(description)
        
        return cluster_names, cluster_descriptions
    
    def _parse_cluster_names(self, response_text: str, unique_clusters: np.ndarray) -> List[str]:
        """
        Parse the LLM response to extract cluster names.
        
        Args:
            response_text: Raw response from LLM
            unique_clusters: Array of unique cluster IDs
            
        Returns:
            List of cluster names in order
        """
        cluster_names = []
        
        # Try to parse the structured response
        for cluster_id in unique_clusters:
            pattern = f"Cluster {cluster_id}:"
            if pattern in response_text:
                # Find the line with this cluster
                lines = response_text.split('\n')
                for line in lines:
                    if line.strip().startswith(pattern):
                        name = line.split(':', 1)[1].strip()
                        # Clean up the name
                        name = name.replace('"', '').replace("'", '').strip()
                        cluster_names.append(name)
                        break
                else:
                    cluster_names.append(f"Cluster {cluster_id}")
            else:
                cluster_names.append(f"Cluster {cluster_id}")
        
        return cluster_names
    
    def _fix_bad_cluster_names(self, cluster_names: List[str], cluster_result: ClusterResult, unique_clusters: np.ndarray) -> List[str]:
        """
        Post-process cluster names to fix any remaining bad combinations.
        
        Args:
            cluster_names: List of cluster names to fix
            cluster_result: ClusterResult object from clustering
            unique_clusters: Array of unique cluster IDs
            
        Returns:
            List of fixed cluster names
        """
        fixed_names = []
        
        for i, cluster_id in enumerate(unique_clusters):
            if i < len(cluster_names):
                name = cluster_names[i]
                
                # Check for bad patterns and fix them
                if '&' in name or ' and ' in name.lower():
                    # Extract the most important word from the cluster
                    cluster_texts = [
                        cluster_result.labels[j] 
                        for j in range(len(cluster_result.labels)) 
                        if cluster_result.cluster_assignments[j] == cluster_id
                    ]
                    name = self._extract_primary_theme(cluster_texts)
                
                # Check for nonsensical combinations
                bad_patterns = ['availability', 'dedication availability', 'skills experience']
                if any(pattern in name.lower() for pattern in bad_patterns):
                    cluster_texts = [
                        cluster_result.labels[j] 
                        for j in range(len(cluster_result.labels)) 
                        if cluster_result.cluster_assignments[j] == cluster_id
                    ]
                    name = self._extract_primary_theme(cluster_texts)
                
                fixed_names.append(name)
            else:
                fixed_names.append(f"Cluster {cluster_id}")
        
        return fixed_names
    
    def _extract_primary_theme(self, cluster_texts: List[str]) -> str:
        """
        Extract the primary theme from a list of cluster texts.
        
        Args:
            cluster_texts: List of texts in the cluster
            
        Returns:
            Primary theme as a cluster name
        """
        # Simple keyword-based theme extraction
        themes = {
            'financial': ['financial', 'fundraising', 'grants', 'contracts', 'literacy'],
            'legal': ['legal', 'compliance', 'governance'],
            'education': ['education', 'child development', 'universities', 'student'],
            'leadership': ['leadership', 'strategic', 'management', 'chamber'],
            'communication': ['communication', 'public relations', 'marketing', 'graphic'],
            'technical': ['data', 'analysis', 'forecasting', 'engineering', 'robotics'],
            'diversity': ['diversity', 'constituency', 'botball'],
            'governance': ['governance', 'board', 'ethics', 'integrity'],
            'affiliations': ['affiliation', 'organizations', 'foundations', 'museums'],
            'commitment': ['commitment', 'passion', 'time', 'availability']
        }
        
        # Count theme matches
        theme_counts = {}
        for theme, keywords in themes.items():
            count = sum(1 for text in cluster_texts for keyword in keywords if keyword in text.lower())
            if count > 0:
                theme_counts[theme] = count
        
        # Return the most common theme
        if theme_counts:
            primary_theme = max(theme_counts, key=theme_counts.get)
            return primary_theme.replace('_', ' ').title()
        
        # Fallback to first word of first text
        if cluster_texts:
            first_text = cluster_texts[0].split()[0]
            return first_text.title()
        
        return "General Skills"
    
    def _create_naming_prompt(self, cluster_texts: List[str], cluster_id: int) -> str:
        """
        Create a prompt for the LLM to generate cluster names (legacy method).
        
        Args:
            cluster_texts: Texts belonging to the cluster
            cluster_id: ID of the cluster
            
        Returns:
            Formatted prompt string
        """
        # Limit the number of examples to avoid token limits
        if len(cluster_texts) > MAX_CLUSTER_EXAMPLES:
            cluster_texts = cluster_texts[:MAX_CLUSTER_EXAMPLES]
        
        examples_text = "\n".join([f"- {text}" for text in cluster_texts])
        
        prompt = f"""Based on the following text examples from a cluster, suggest a concise, descriptive name (2-4 words) that captures the common theme or topic:

{examples_text}

The cluster contains {len(cluster_texts)} items total. 

IMPORTANT: Use a single, focused concept. Do NOT use "&" or "and" in the name. Choose the most prominent theme rather than combining multiple concepts.

Please provide only the cluster name, nothing else."""
        
        return prompt
    
    def visualize_clusters(self, 
                          cluster_result: ClusterResult, 
                          save_path: Optional[str] = None) -> None:
        """
        Create a visualization of the clusters using PCA.
        
        Args:
            cluster_result: ClusterResult object from clustering
            save_path: Optional path to save the plot
        """
        print("Creating cluster visualization...")
        
        # Reduce dimensions for visualization
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(cluster_result.embeddings)
        
        # Create the plot
        plt.figure(figsize=FIGURE_SIZE)
        
        # Plot clusters
        unique_clusters = np.unique(cluster_result.cluster_assignments)
        colors = plt.cm.get_cmap(COLOR_PALETTE)(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster_id in enumerate(unique_clusters):
            mask = cluster_result.cluster_assignments == cluster_id
            cluster_name = cluster_result.cluster_names[i] if i < len(cluster_result.cluster_names) else f"Cluster {cluster_id}"
            
            plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                       c=[colors[i]], label=cluster_name, alpha=0.7, s=50)
        
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        plt.title('K-means Clustering Results (PCA Visualization)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()
    
    def save_results(self, 
                    cluster_result: ClusterResult, 
                    output_path: str) -> None:
        """
        Save clustering results to a JSON file.
        
        Args:
            cluster_result: ClusterResult object to save
            output_path: Path to save the results
        """
        results = {
            "labels": cluster_result.labels,
            "cluster_assignments": cluster_result.cluster_assignments.tolist(),
            "cluster_names": cluster_result.cluster_names,
            "cluster_descriptions": cluster_result.cluster_descriptions,
            "silhouette_score": cluster_result.silhouette_score,
            "transformer_model": self.transformer_model_name,
            "llm_provider": self.llm_provider
        }
        
        # Add model-specific information
        if self.llm_provider == "openai":
            results["llm_model"] = self.openai_model
        elif self.llm_provider == "gemini":
            results["llm_model"] = self.gemini_model
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to {output_path}")
    
    def analyze_clusters(self, 
                        texts: List[str], 
                        n_clusters: Optional[int] = None,
                        find_optimal: bool = True,
                        visualize: bool = True,
                        save_results: bool = True,
                        output_dir: str = DEFAULT_OUTPUT_DIR) -> ClusterResult:
        """
        Complete analysis pipeline: clustering + naming + visualization + saving.
        
        Args:
            texts: List of text strings to analyze
            n_clusters: Number of clusters (if None, will find optimal)
            find_optimal: Whether to find optimal number of clusters
            visualize: Whether to create visualization
            save_results: Whether to save results to file
            output_dir: Directory to save outputs
            
        Returns:
            ClusterResult object with complete analysis
        """
        # Create output directory
        if save_results:
            os.makedirs(output_dir, exist_ok=True)
        
        # Perform clustering
        cluster_result = self.perform_clustering(texts, n_clusters, find_optimal)
        
        # Generate cluster names and descriptions
        cluster_result.cluster_names, cluster_result.cluster_descriptions = self.generate_cluster_names(cluster_result)
        
        # Create summary
        print("\n" + "="*50)
        print("CLUSTERING ANALYSIS SUMMARY")
        print("="*50)
        print(f"Total texts analyzed: {len(texts)}")
        print(f"Number of clusters: {len(np.unique(cluster_result.cluster_assignments))}")
        print(f"Silhouette score: {cluster_result.silhouette_score:.3f}")
        print("\nCluster names and sizes:")
        
        unique_clusters = np.unique(cluster_result.cluster_assignments)
        for i, cluster_id in enumerate(unique_clusters):
            cluster_size = np.sum(cluster_result.cluster_assignments == cluster_id)
            cluster_name = cluster_result.cluster_names[i] if i < len(cluster_result.cluster_names) else f"Cluster {cluster_id}"
            print(f"  {cluster_name}: {cluster_size} items")
        
        # Visualize if requested
        if visualize:
            viz_path = os.path.join(output_dir, "cluster_visualization.png") if save_results else None
            self.visualize_clusters(cluster_result, viz_path)
        
        # Save results if requested
        if save_results:
            results_path = os.path.join(output_dir, "clustering_results.json")
            self.save_results(cluster_result, results_path)
        
        return cluster_result


def main():
    """
    Example usage of the ClusterAnalyzer.
    """
    # Example data - replace with your actual text data
    sample_texts = [
        "Machine learning algorithms for data analysis",
        "Deep learning neural networks and AI",
        "Natural language processing techniques",
        "Computer vision and image recognition",
        "Data science and statistical modeling",
        "Python programming and software development",
        "Web development with JavaScript and React",
        "Mobile app development for iOS and Android",
        "Database design and SQL optimization",
        "Cloud computing and AWS services",
        "Cybersecurity and network protection",
        "Blockchain technology and cryptocurrencies",
        "DevOps and continuous integration",
        "Software testing and quality assurance",
        "User experience design and interface",
        "Project management and agile methodologies",
        "Business intelligence and analytics",
        "Marketing automation and CRM systems",
        "Financial modeling and investment analysis",
        "Healthcare technology and medical devices"
    ]
    
    # Initialize the analyzer
    try:
        analyzer = ClusterAnalyzer()
        
        # Perform complete analysis
        results = analyzer.analyze_clusters(
            texts=sample_texts,
            n_clusters=5,  # You can set this to None to find optimal automatically
            find_optimal=False,  # Set to True to automatically find optimal clusters
            visualize=True,
            save_results=True
        )
        
        print("\nAnalysis completed successfully!")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        print("Make sure you have set your OPENAI_API_KEY environment variable.")


if __name__ == "__main__":
    main()
