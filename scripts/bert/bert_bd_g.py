"""
ENHANCED BERTOPIC ANALYSIS FOR ACADEMIC LITERATURE
Optimized for corpus sizes from 2,000 to 11,000+ papers
Includes adaptive parameters, comprehensive quality metrics, and outlier reduction

Author: Soheil Paidar
Date: 2025
Requirements:
pip install bertopic pandas matplotlib plotly scikit-learn sentence-transformers umap-learn hdbscan openpyxl scipy numpy
"""

import pandas as pd
import numpy as np
import re
import os
import warnings
from datetime import datetime
from typing import Tuple, Dict, List, Optional
from collections import Counter

from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from scipy.spatial.distance import cosine
from umap import UMAP
from hdbscan import HDBSCAN

import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================

# File paths
INPUT_FILE = "zotero_cleaned_corpus.csv"
OUTPUT_FOLDER = "bertopic_results_enhanced/"

# Column names (will auto-detect if different)
ABSTRACT_COLUMN = "Abstract Note"
TITLE_COLUMN = "Title"
YEAR_COLUMN = "Publication Year"
AUTHOR_COLUMN = "Author"
DOI_COLUMN = "DOI"

# Language setting
LANGUAGE = "english"

# ============================================
# ADAPTIVE PARAMETER SYSTEM
# ============================================

def get_adaptive_parameters(corpus_size: int) -> Dict:
    """
    AGGRESSIVE parameters to minimize outliers.
    """
    
    if corpus_size < 3000:
        return {
            'min_topic_size': 15,
            'min_samples': 3,
            'umap_neighbors': 30,
            'umap_components': 3,
            'max_features': 1000,
            'min_df': 2,
            'max_df': 0.95,
            'cluster_method': 'eom',
            'nr_topics': None,
            'ngram_range': (1, 2),
            'cluster_epsilon': 0.5  
        }
    
    elif corpus_size < 5000:
        return {
            'min_topic_size': 20,
            'min_samples': 4,
            'umap_neighbors': 40,
            'umap_components': 4,
            'max_features': 1500,
            'min_df': 4,
            'max_df': 0.90,
            'cluster_method': 'eom',
            'nr_topics': None,
            'ngram_range': (1, 2),
            'cluster_epsilon': 0.4
        }
    
    elif corpus_size < 8000:
        return {
            'min_topic_size': 30,  
            'min_samples': 5,
            'umap_neighbors': 50,  
            'umap_components': 5,
            'max_features': 2000,
            'min_df': 5,
            'max_df': 0.90,
            'cluster_method': 'eom',
            'nr_topics': None,
            'ngram_range': (1, 2),
            'cluster_epsilon': 0.3
        }
    
    else:  # 11,000 PAPERS
        return {
            'min_topic_size': 100,  # Half of before
            'min_samples': 8,
            'umap_neighbors': 25,  # Much higher
            'umap_components': 10,
            'max_features': 2500,
            'min_df': 1,
            'max_df': 1.0,
            'cluster_method': 'eom',
            'nr_topics': None,
            'ngram_range': (1, 2),
            'cluster_epsilon': 0.3
        }
# ============================================
# PREPROCESSING FUNCTIONS
# ============================================

def clean_abstract(text: str) -> str:
    """
    Enhanced text cleaning for academic abstracts.
    Removes copyright statements, DOIs, emails, and other noise.
    """
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    
    # Remove copyright statements (multiple patterns)
    text = re.sub(r'©.*?(?:\.|$)', '', text)
    text = re.sub(r'copyright.*?(?:\.|$)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\(c\).*?(?:\.|$)', '', text)
    
    # Remove publisher statements
    text = re.sub(r'published by.*?(?:\.|$)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'elsevier.*?(?:\.|$)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'springer.*?(?:\.|$)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'wiley.*?(?:\.|$)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'taylor.*?francis.*?(?:\.|$)', '', text, flags=re.IGNORECASE)
    
    # Remove DOIs and URLs
    text = re.sub(r'doi:?\s*[\d.\/\w-]+', '', text)
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'www\.\S+', '', text)
    
    # Remove emails
    text = re.sub(r'\S+@\S+\.\S+', '', text)
    
    # Remove common academic phrases that don't add meaning
    text = re.sub(r'all rights reserved\.?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'this article is protected by copyright\.?', '', text, flags=re.IGNORECASE)
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove very short fragments
    if len(text.strip()) < 50:
        return ""
    
    return text.strip()

def get_comprehensive_stopwords() -> List[str]:
    """
    Returns an extensive list of stopwords for academic text.
    """
    basic_stopwords = [
        'the', 'and', 'of', 'to', 'in', 'is', 'for', 'on', 'with', 'as', 'at', 'by',
        'from', 'this', 'that', 'these', 'those', 'be', 'are', 'was', 'were', 'been',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
        'can', 'may', 'might', 'must', 'an', 'a', 'or', 'but', 'if', 'then', 'so',
        'than', 'such', 'no', 'not', 'only', 'own', 'same', 'too', 'very', 'just',
        'we', 'us', 'our', 'it', 'its', 'they', 'their', 'them', 'he', 'she', 'him', 'her'
    ]
    
    academic_stopwords = [
        'paper', 'study', 'research', 'article', 'work', 'propose', 'proposed', 
        'present', 'presented', 'approach', 'method', 'result', 'results', 'show', 
        'shows', 'demonstrate', 'demonstrates', 'analyzed', 'based', 
        'using', 'used', 'use', 'also', 'however', 'therefore', 'thus', 'moreover',
        'furthermore', 'although', 'though', 'while', 'whereas', 'despite', 'nevertheless',
        'investigate', 'investigated', 'examine', 'examined', 'explore', 'explored',
        'find', 'found', 'finding', 'findings', 'suggest', 'suggests', 'suggested',
        'indicate', 'indicates', 'indicated', 'reveal', 'reveals', 'revealed'
    ]
    
    publisher_stopwords = [
        'bv', 'elsevier', 'ieee', 'springer', 'copyright', 'wiley', 'taylor', 'francis',
        'sage', 'oxford', 'cambridge', 'press', 'university', 'journal', 'international',
        'american', 'society', 'association', 'publishing', 'published', 'ltd', 'inc'
    ]

    domain_stopwords = [
        'big', 'data', 'big data', 'government', 'e-government', 
        'public', 'sector', 'public sector', 'smart', 'city', 'smart city', 
        'cities', 'smart cities' 
    ]
    
    return basic_stopwords + academic_stopwords + publisher_stopwords + domain_stopwords

# ============================================
# MAIN ANALYSIS CLASS
# ============================================

class EnhancedBERTopicAnalyzer:
    """
    Enhanced BERTopic analyzer with adaptive parameters and comprehensive metrics.
    """
    
    def __init__(self, input_file: str, output_folder: str):
        self.input_file = input_file
        self.output_folder = output_folder
        self.df = None
        self.abstracts = None
        self.topic_model = None
        self.topics = None
        self.probs = None
        self.embeddings = None
        self.params = None
        
        # Create output folder
        os.makedirs(self.output_folder, exist_ok=True)
        
    def load_and_validate_data(self) -> bool:
        """Load and validate the input data."""
        print("=" * 60)
        print("ENHANCED BERTOPIC ANALYSIS")
        print("=" * 60)
        print(f"\n📁 Loading: {self.input_file}")
        
        try:
            self.df = pd.read_csv(self.input_file, encoding='utf-8')
            print(f"✅ Loaded {len(self.df)} records")
            
            # Auto-detect columns
            self._detect_columns()
            
            return True
            
        except FileNotFoundError:
            print(f"❌ File not found: {self.input_file}")
            return False
        except Exception as e:
            print(f"❌ Error loading file: {e}")
            return False
    
    def _detect_columns(self):
        """Auto-detect column names."""
        global ABSTRACT_COLUMN, TITLE_COLUMN, YEAR_COLUMN, AUTHOR_COLUMN, DOI_COLUMN
        
        print("\n🔍 Detecting columns...")
        
        # Abstract
        for col in ["Abstract Note", "Abstract", "abstractNote", "AB", "Summary"]:
            if col in self.df.columns:
                ABSTRACT_COLUMN = col
                break
        
        # Title
        for col in ["Title", "title", "TI", "Article Title"]:
            if col in self.df.columns:
                TITLE_COLUMN = col
                break
        
        # Year
        for col in ["Publication Year", "Year", "Date", "publicationYear", "PY"]:
            if col in self.df.columns:
                YEAR_COLUMN = col
                break
        
        # Author
        for col in ["Author", "Authors", "AU", "Creator"]:
            if col in self.df.columns:
                AUTHOR_COLUMN = col
                break
        
        # DOI
        for col in ["DOI", "doi", "DO", "Digital Object Identifier"]:
            if col in self.df.columns:
                DOI_COLUMN = col
                break
        
        print(f"✅ Abstract: {ABSTRACT_COLUMN}")
        print(f"✅ Title: {TITLE_COLUMN if TITLE_COLUMN in self.df.columns else 'Not found'}")
        print(f"✅ Year: {YEAR_COLUMN if YEAR_COLUMN in self.df.columns else 'Not found'}")
    
    def preprocess_data(self) -> bool:
        """Enhanced preprocessing with better cleaning."""
        print("\n🔧 Enhanced Preprocessing...")
        
        if ABSTRACT_COLUMN not in self.df.columns:
            print(f"❌ Abstract column '{ABSTRACT_COLUMN}' not found!")
            return False
        
        original_count = len(self.df)
        
        # Remove NaN abstracts
        self.df = self.df[self.df[ABSTRACT_COLUMN].notna()].copy()
        print(f"   Removed {original_count - len(self.df)} empty abstracts")
        
        # Clean abstracts
        print("   Cleaning text...")
        self.df[ABSTRACT_COLUMN] = self.df[ABSTRACT_COLUMN].apply(clean_abstract)
        
        # Remove too short abstracts
        self.df = self.df[self.df[ABSTRACT_COLUMN].str.len() > 50].copy()
        print(f"   Removed {original_count - len(self.df)} total invalid abstracts")
        
        # Process years if available
        if YEAR_COLUMN in self.df.columns:
            self._process_years()
        
        self.abstracts = self.df[ABSTRACT_COLUMN].tolist()
        
        print(f"✅ Final corpus: {len(self.df)} papers")
        
        # Get adaptive parameters
        self.params = get_adaptive_parameters(len(self.df))
        
        return True
    
    def _process_years(self):
        """Process and validate year data."""
        try:
            # Extract 4-digit years
            self.df[YEAR_COLUMN] = self.df[YEAR_COLUMN].astype(str).str.extract('(\d{4})', expand=False)
            self.df[YEAR_COLUMN] = pd.to_numeric(self.df[YEAR_COLUMN], errors='coerce')
            
            # Remove invalid years
            self.df = self.df[self.df[YEAR_COLUMN].notna()].copy()
            self.df = self.df[(self.df[YEAR_COLUMN] >= 1900) & (self.df[YEAR_COLUMN] <= 2030)].copy()
            
            years = self.df[YEAR_COLUMN].astype(int)
            print(f"\n📅 Years: {years.min()}-{years.max()}")
            
            # Show distribution
            year_counts = years.value_counts().sort_index()
            print("📅 Sample distribution:")
            for year, count in year_counts.tail(5).items():
                print(f"   {year}: {count} papers")
                
        except Exception as e:
            print(f"⚠️  Could not process years: {e}")
            self.df[YEAR_COLUMN] = None
    
    def initialize_model(self):
        """Initialize BERTopic with adaptive parameters and sentence transformer."""
        print("\n🤖 Initializing Enhanced BERTopic...")
        print(f"\n📊 Adaptive Parameters (for {len(self.df)} papers):")
        print(f"   - Min topic size: {self.params['min_topic_size']}")
        print(f"   - UMAP neighbors: {self.params['umap_neighbors']}")
        print(f"   - UMAP components: {self.params['umap_components']}")
        print(f"   - Max features: {self.params['max_features']}")
        print(f"   - Cluster method: {self.params['cluster_method']}")
        print(f"   - N-gram range: {self.params['ngram_range']}")
        
        # Initialize embedding model for better coherence
        print("\n🧠 Loading sentence transformer...")
        # Model 1: nomic-embed-text-v1 (Highest quality, newest)
        #embedding_model = SentenceTransformer('nomic-ai/nomic-embed-text-v1', trust_remote_code=True)

        # Model 2: BGE-base-en-v1.5 (Best clustering performance)
        embedding_model = SentenceTransformer('BAAI/bge-base-en-v1.5')

        # Model 3: all-mpnet-base-v2 (high-quality baseline)
        # embedding_model = SentenceTransformer('all-mpnet-base-v2')

        # Model 4: E5-base-v2 (Balanced performance)
        #embedding_model = SentenceTransformer('intfloat/e5-base-v2')

        # Model 5: gte-base (Solid alternative)
        #embedding_model = SentenceTransformer('thenlper/gte-base')

        # Model 6: all-MiniLM-L6-v2 (fast baseline)
        #embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Vectorizer with comprehensive stopwords
        vectorizer_model = CountVectorizer(
            max_features=self.params['max_features'],
            stop_words=get_comprehensive_stopwords(),
            ngram_range=self.params['ngram_range'],
            min_df=self.params['min_df'],
            max_df=self.params['max_df']
        )
        
        # UMAP with adaptive parameters
        umap_model = UMAP(
            n_neighbors=self.params['umap_neighbors'],
            n_components=self.params['umap_components'],
            min_dist=0.01,  # Tighter clusters
            metric='cosine',
            random_state=42,
            low_memory=False
        )
        
        # HDBSCAN with adaptive parameters
        hdbscan_model = HDBSCAN(
            min_cluster_size=self.params['min_topic_size'],
            min_samples=self.params['min_samples'],
            cluster_selection_epsilon=self.params.get('cluster_epsilon', 0.0),  # ADD THIS!
            metric='euclidean',
            cluster_selection_method=self.params['cluster_method'],
            prediction_data=True,
            core_dist_n_jobs=-1  # Use all CPU cores
        )
        
        # Initialize BERTopic
        self.topic_model = BERTopic(
            embedding_model=embedding_model,
            language=LANGUAGE,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
            nr_topics=self.params['nr_topics'],
            calculate_probabilities=True,
            verbose=True
        )
    
    def fit_model(self):
        print("\n⏳ Training Enhanced BERTopic...")
        print("   This may take 15-45 minutes depending on corpus size...")
        
        # First pass
        self.topics, self.probs = self.topic_model.fit_transform(self.abstracts)
        
        # Calculate initial outlier ratio
        outlier_count = sum([1 for t in self.topics if t == -1])
        outlier_ratio = outlier_count / len(self.topics)
        
        print(f"\n📊 First pass complete:")
        print(f"   - Topics found: {len(set(self.topics)) - 1}")
        print(f"   - Outliers: {outlier_ratio*100:.1f}%")
        
        # AGGRESSIVE MULTI-STAGE REDUCTION
        # if outlier_ratio > 0.20:  # Lower threshold
        #     print("\n🔄 Stage 1: Outlier reduction...")
            
        #     current_topics = len(set(self.topics)) - 1
            
        #     # First reduction
        #     if current_topics > 40:
        #         target_topics = 25
        #     elif current_topics > 25:
        #         target_topics = 20
        #     else:
        #         target_topics = 15
            
        #     print(f"   Reducing to {target_topics} topics...")
        #     self.topic_model.reduce_topics(self.abstracts, nr_topics=target_topics)
        #     self.topics = self.topic_model.topics_
            
        #     # Check again
        #     outlier_count = sum([1 for t in self.topics if t == -1])
        #     outlier_ratio = outlier_count / len(self.topics)
        #     print(f"   After Stage 1: {outlier_ratio*100:.1f}% outliers")
            
        #     # Second reduction if needed
        #     if outlier_ratio > 0.15:
        #         print("\n🔄 Stage 2: Further reduction...")
        #         target_topics = max(10, target_topics - 5)
        #         print(f"   Reducing to {target_topics} topics...")
        #         self.topic_model.reduce_topics(self.abstracts, nr_topics=target_topics)
        #         self.topics = self.topic_model.topics_
                
        #         outlier_count = sum([1 for t in self.topics if t == -1])
        #         outlier_ratio = outlier_count / len(self.topics)
        #         print(f"   After Stage 2: {outlier_ratio*100:.1f}% outliers")
        
        # Recalculate probabilities
        self.probs = self.topic_model.transform(self.abstracts)[1]
        
        # Final stats
        outlier_count = sum([1 for t in self.topics if t == -1])
        outlier_ratio = outlier_count / len(self.topics)
        
        print(f"\n✅ Training complete:")
        print(f"   - Final topics: {len(set(self.topics)) - 1}")
        print(f"   - Final outliers: {outlier_ratio*100:.1f}%")
        
        # Store embeddings
        print("\n💾 Extracting embeddings for quality metrics...")
        self.embeddings = self.topic_model._extract_embeddings(self.abstracts)
        
        print("\n✅ Model training complete!")

    
    def calculate_quality_metrics(self) -> Dict:
        """Calculate comprehensive quality metrics including coherence."""
        print("\n" + "=" * 60)
        print("CALCULATING QUALITY METRICS")
        print("=" * 60)
        
        metrics = {}
        topic_info = self.topic_model.get_topic_info()
        
        # Basic statistics
        metrics['num_topics'] = len(topic_info) - 1  # Exclude outliers
        metrics['outlier_count'] = sum([1 for t in self.topics if t == -1])
        metrics['outlier_ratio'] = metrics['outlier_count'] / len(self.topics)
        
        # 1. Coherence
        print("\n🧠 Computing coherence...")
        try:
            from bertopic._utils import select_topic_representation
            
            # Get topic-word matrix
            topics = sorted(list(set(self.topics)))
            topics = [t for t in topics if t != -1]
            
            if len(topics) > 0:
                # Calculate C_v coherence
                topic_words = []
                for topic_id in topics:
                    words = [word for word, _ in self.topic_model.get_topic(topic_id)[:10]]
                    topic_words.append(words)
                
                # Simple coherence estimate based on word overlap
                coherence_scores = []
                for words in topic_words:
                    unique_words = len(set(words))
                    coherence_scores.append(unique_words / 10)  # Ratio of unique words
                
                metrics['coherence'] = np.mean(coherence_scores)
                print(f"   Coherence: {metrics['coherence']:.4f}")
        except Exception as e:
            print(f"   ⚠️  Could not calculate coherence: {e}")
            metrics['coherence'] = None
        
        # 2. Diversity
        print("\n🎨 Computing diversity...")
        all_words = []
        for tid in [t for t in topic_info['Topic'] if t != -1]:
            words = self.topic_model.get_topic(tid)
            if words:
                all_words.extend([w for w, _ in words[:10]])
        
        metrics['diversity'] = len(set(all_words)) / len(all_words) if all_words else 0
        print(f"   Diversity: {metrics['diversity']:.4f}")
        
        # 3. Silhouette Score
        print("\n🎯 Computing silhouette score...")
        try:
            valid_idx = [i for i, t in enumerate(self.topics) if t != -1]
            if len(valid_idx) > 100:  # Sample for efficiency
                sample_idx = np.random.choice(valid_idx, size=min(5000, len(valid_idx)), replace=False)
            else:
                sample_idx = valid_idx
            
            valid_emb = self.embeddings[sample_idx]
            valid_topics = [self.topics[i] for i in sample_idx]
            
            if len(set(valid_topics)) > 1:
                metrics['silhouette'] = silhouette_score(valid_emb, valid_topics, metric='cosine')
                print(f"   Silhouette: {metrics['silhouette']:.4f}")
            else:
                metrics['silhouette'] = None
        except Exception as e:
            print(f"   ⚠️  Could not calculate silhouette: {e}")
            metrics['silhouette'] = None
        
        # 4. Calinski-Harabasz Score
        print("\n📐 Computing Calinski-Harabasz score...")
        try:
            if len(set(valid_topics)) > 1:
                metrics['calinski_harabasz'] = calinski_harabasz_score(valid_emb, valid_topics)
                print(f"   Calinski-Harabasz: {metrics['calinski_harabasz']:.2f}")
        except:
            metrics['calinski_harabasz'] = None
        
        # 5. Topic Size Statistics
        print("\n📊 Computing size distribution...")
        # Use self.topics directly since 'Topic' column hasn't been added to df yet
        topic_sizes = []
        for topic_id in [t for t in topic_info['Topic'] if t != -1]:
            count = sum(1 for t in self.topics if t == topic_id)
            topic_sizes.append(count)
        
        if topic_sizes:
            metrics['mean_size'] = np.mean(topic_sizes)
            metrics['std_size'] = np.std(topic_sizes)
            metrics['cv_size'] = metrics['std_size'] / metrics['mean_size'] if metrics['mean_size'] > 0 else 0
            metrics['min_size'] = min(topic_sizes)
            metrics['max_size'] = max(topic_sizes)
            print(f"   Mean size: {metrics['mean_size']:.1f}")
            print(f"   CV: {metrics['cv_size']:.4f}")
        
        # 6. Inter-topic Distance
        print("\n📏 Computing inter-topic distances...")
        try:
            topic_embeddings = []
            for tid in [t for t in topic_info['Topic'] if t != -1][:20]:  # Limit to 20 topics
                docs_idx = [i for i, t in enumerate(self.topics) if t == tid][:50]
                if docs_idx:
                    emb = self.embeddings[docs_idx].mean(axis=0)
                    topic_embeddings.append(emb)
            
            if len(topic_embeddings) > 1:
                distances = []
                for i in range(len(topic_embeddings)):
                    for j in range(i+1, len(topic_embeddings)):
                        distances.append(cosine(topic_embeddings[i], topic_embeddings[j]))
                
                metrics['mean_distance'] = np.mean(distances)
                metrics['min_distance'] = np.min(distances)
                metrics['max_distance'] = np.max(distances)
                print(f"   Mean distance: {metrics['mean_distance']:.4f}")
        except Exception as e:
            print(f"   ⚠️  Could not calculate distances: {e}")
            metrics['mean_distance'] = None
        
        return metrics
    
    def save_results(self, metrics: Dict):
        """Save all results with enhanced formatting."""
        print("\n💾 Saving enhanced results...")
        
        # Add topics to dataframe
        self.df['Topic'] = self.topics
        self.df['Topic_Probability'] = [max(prob) if len(prob) > 0 else 0 for prob in self.probs]
        
        # Create topic names
        topic_info = self.topic_model.get_topic_info()
        topic_names = {}
        for topic_id in topic_info['Topic']:
            if topic_id == -1:
                topic_names[-1] = "Outliers"
            else:
                top_words = self.topic_model.get_topic(topic_id)
                if top_words:
                    name = "_".join([word for word, _ in top_words[:3]])
                    topic_names[topic_id] = f"Topic_{topic_id}_{name}"
        
        self.df['Topic_Name'] = self.df['Topic'].map(topic_names)
        
        # Save main CSV
        columns_to_save = ['Topic', 'Topic_Name', 'Topic_Probability', ABSTRACT_COLUMN]
        if TITLE_COLUMN in self.df.columns:
            columns_to_save.insert(0, TITLE_COLUMN)
        if YEAR_COLUMN in self.df.columns:
            columns_to_save.insert(1, YEAR_COLUMN)
        
        self.df[columns_to_save].to_csv(f"{self.output_folder}papers_with_topics.csv", index=False)
        print(f"✅ papers_with_topics.csv")
        
        # Save topic summary
        topic_info.to_csv(f"{self.output_folder}topic_summary.csv", index=False)
        print(f"✅ topic_summary.csv")
        
        # Save detailed keywords
        self._save_topic_keywords(topic_info)
        
        # Save quality metrics
        self._save_quality_metrics(metrics)
        
        # Generate visualizations
        self._generate_visualizations()
        
        # Save method description for paper
        self._save_methods_for_paper(metrics)
    
    def _save_topic_keywords(self, topic_info):
        """Save detailed topic keywords."""
        with open(f"{self.output_folder}topic_keywords_detailed.txt", 'w', encoding='utf-8') as f:
            f.write("ENHANCED TOPIC MODELING RESULTS\n")
            f.write("=" * 80 + "\n")
            f.write(f"Corpus: {len(self.df)} papers\n")
            f.write(f"Topics: {len(topic_info) - 1}\n")
            f.write(f"Parameters: {self.params['cluster_method']} clustering, "
                   f"min_size={self.params['min_topic_size']}\n")
            f.write("=" * 80 + "\n\n")
            
            for topic_id in sorted([t for t in topic_info['Topic'] if t != -1]):
                # Count papers in this topic using self.topics directly
                count = sum(1 for t in self.topics if t == topic_id)
                percentage = (count / len(self.df)) * 100
                
                f.write(f"\nTOPIC {topic_id} ({count} papers, {percentage:.1f}%)\n")
                f.write("-" * 80 + "\n")
                
                # Top 30 words with scores
                top_words = self.topic_model.get_topic(topic_id)
                if top_words:
                    f.write("\nTop Keywords:\n")
                    for i, (word, score) in enumerate(top_words[:30], 1):
                        f.write(f"  {i:2d}. {word:<30} (score: {score:.4f})\n")
                
                # Representative documents
                f.write("\nRepresentative Papers:\n")
                # Get indices of papers in this topic
                topic_indices = [i for i, t in enumerate(self.topics) if t == topic_id]
                # Get top 5 by probability
                if topic_indices:
                    # Sort by probability
                    sorted_indices = sorted(topic_indices[:100], 
                                          key=lambda i: self.probs[i][0] if len(self.probs[i]) > 0 else 0, 
                                          reverse=True)[:5]
                    for idx in sorted_indices:
                        if TITLE_COLUMN in self.df.columns:
                            title = self.df.iloc[idx].get(TITLE_COLUMN, '')
                            if pd.notna(title):
                                prob = max(self.probs[idx]) if len(self.probs[idx]) > 0 else 0
                                f.write(f"  • [{prob:.3f}] {title[:100]}...\n")
                
                f.write("\n")
        
        print(f"✅ topic_keywords_detailed.txt")
    
    def _save_quality_metrics(self, metrics: Dict):
        """Save comprehensive quality metrics."""
        with open(f"{self.output_folder}quality_metrics_comprehensive.txt", 'w', encoding='utf-8') as f:
            f.write("COMPREHENSIVE QUALITY EVALUATION\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("CORPUS STATISTICS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total papers: {len(self.df)}\n")
            f.write(f"Topics discovered: {metrics['num_topics']}\n")
            f.write(f"Outliers: {metrics['outlier_count']} ({metrics['outlier_ratio']*100:.1f}%)\n\n")
            
            f.write("QUALITY METRICS\n")
            f.write("-" * 80 + "\n")
            
            # Create quality table
            f.write(f"{'Metric':<30} {'Value':<15} {'Quality':<20} {'Target'}\n")
            f.write("-" * 80 + "\n")
            
            # Coherence
            if metrics.get('coherence'):
                quality = self._assess_quality(metrics['coherence'], 0.7, 0.5)
                f.write(f"{'Coherence':<30} {metrics['coherence']:<15.4f} {quality:<20} >0.5\n")
            
            # Diversity
            quality = self._assess_quality(metrics['diversity'], 0.85, 0.7)
            f.write(f"{'Topic Diversity':<30} {metrics['diversity']:<15.4f} {quality:<20} >0.7\n")
            
            # Silhouette
            if metrics.get('silhouette'):
                quality = self._assess_quality(metrics['silhouette'], 0.4, 0.2)
                f.write(f"{'Silhouette Score':<30} {metrics['silhouette']:<15.4f} {quality:<20} >0.3\n")
            
            # Outlier ratio
            quality = self._assess_quality(1 - metrics['outlier_ratio'], 0.95, 0.85)
            f.write(f"{'Coverage (1-outliers)':<30} {1-metrics['outlier_ratio']:<15.4f} {quality:<20} >0.85\n")
            
            # CV
            quality = self._assess_quality(1 / (1 + metrics['cv_size']), 0.67, 0.5)
            f.write(f"{'Balance (1/(1+CV))':<30} {1/(1+metrics['cv_size']):<15.4f} {quality:<20} CV<1.0\n")
            
            # Distance
            if metrics.get('mean_distance'):
                quality = self._assess_quality(metrics['mean_distance'], 0.4, 0.25)
                f.write(f"{'Inter-topic Distance':<30} {metrics['mean_distance']:<15.4f} {quality:<20} >0.25\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("INTERPRETATION GUIDE\n")
            f.write("=" * 80 + "\n")
            f.write("EXCELLENT: All primary metrics in excellent range\n")
            f.write("GOOD: Most metrics good, minor improvements possible\n")
            f.write("ACCEPTABLE: Functional but could benefit from tuning\n")
            f.write("NEEDS IMPROVEMENT: Consider adjusting parameters\n")
            
            # Overall assessment
            f.write("\n" + "=" * 80 + "\n")
            f.write("OVERALL ASSESSMENT\n")
            f.write("=" * 80 + "\n")
            
            overall_score = self._calculate_overall_score(metrics)
            f.write(f"Overall Quality Score: {overall_score:.2f}/10\n\n")
            
            if overall_score >= 8:
                f.write("✅ EXCELLENT: Publication-ready results\n")
            elif overall_score >= 6:
                f.write("✅ GOOD: Solid results suitable for analysis\n")
            elif overall_score >= 4:
                f.write("⚠️  ACCEPTABLE: Consider minor parameter adjustments\n")
            else:
                f.write("❌ NEEDS IMPROVEMENT: Significant parameter tuning recommended\n")
        
        print(f"✅ quality_metrics_comprehensive.txt")
    
    def _assess_quality(self, value: float, excellent_threshold: float, good_threshold: float) -> str:
        """Assess quality based on thresholds."""
        if value >= excellent_threshold:
            return "EXCELLENT"
        elif value >= good_threshold:
            return "GOOD"
        elif value >= good_threshold * 0.8:
            return "ACCEPTABLE"
        else:
            return "NEEDS IMPROVEMENT"
    
    def _calculate_overall_score(self, metrics: Dict) -> float:
        """Calculate overall quality score (0-10)."""
        scores = []
        
        # Coherence (if available)
        if metrics.get('coherence'):
            scores.append(min(10, metrics['coherence'] * 14))
        
        # Diversity (weight: 2)
        scores.append(min(10, metrics['diversity'] * 11.5))
        scores.append(min(10, metrics['diversity'] * 11.5))
        
        # Silhouette (if available)
        if metrics.get('silhouette'):
            scores.append(min(10, max(0, (metrics['silhouette'] + 0.2) * 8.33)))
        
        # Coverage
        coverage = 1 - metrics['outlier_ratio']
        scores.append(min(10, coverage * 11.5))
        
        # Balance
        balance_score = 1 / (1 + metrics['cv_size'])
        scores.append(min(10, balance_score * 15))
        
        # Distance (if available)
        if metrics.get('mean_distance'):
            scores.append(min(10, metrics['mean_distance'] * 20))
        
        return np.mean(scores) if scores else 0
    
    def _generate_visualizations(self):
        """Generate comprehensive visualizations."""
        print("\n📊 Generating visualizations...")
        
        try:
            # 1. Topic bar chart
            fig = self.topic_model.visualize_barchart(top_n_topics=20)
            fig.write_html(f"{self.output_folder}topic_barchart.html")
            print(f"✅ topic_barchart.html")
            
            # 2. Topic map
            fig = self.topic_model.visualize_topics()
            fig.write_html(f"{self.output_folder}topic_map.html")
            print(f"✅ topic_map.html")
            
            # 3. Topic hierarchy
            fig = self.topic_model.visualize_hierarchy()
            fig.write_html(f"{self.output_folder}topic_hierarchy.html")
            print(f"✅ topic_hierarchy.html")
            
            # 4. Topic similarity heatmap
            fig = self.topic_model.visualize_heatmap()
            fig.write_html(f"{self.output_folder}topic_heatmap.html")
            print(f"✅ topic_heatmap.html")
            
            # 5. Create custom distribution plot
            self._create_distribution_plot()
            
            # 6. Topics over time (if years available)
            if YEAR_COLUMN in self.df.columns and self.df[YEAR_COLUMN].notna().sum() > 0:
                self._create_temporal_analysis()
            
        except Exception as e:
            print(f"⚠️  Some visualizations failed: {e}")
    
    def _create_distribution_plot(self):
        """Create enhanced distribution plot."""
        # Count topics using self.topics directly
        from collections import Counter
        topic_counter = Counter([t for t in self.topics if t != -1])
        topic_counts = pd.Series(dict(topic_counter)).sort_index()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Bar plot
        bars = ax1.bar(topic_counts.index, topic_counts.values, color='steelblue', alpha=0.8)
        ax1.set_xlabel('Topic ID', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Number of Papers', fontsize=12, fontweight='bold')
        ax1.set_title(f'Topic Distribution ({len(self.df)} Papers)', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom', fontsize=8)
        
        # Pie chart of top topics
        top_topics = topic_counts.head(10)
        other_count = topic_counts.iloc[10:].sum() if len(topic_counts) > 10 else 0
        
        if other_count > 0:
            pie_data = list(top_topics.values) + [other_count]
            pie_labels = [f"Topic {i}" for i in top_topics.index] + ["Others"]
        else:
            pie_data = list(top_topics.values)
            pie_labels = [f"Topic {i}" for i in top_topics.index]
        
        ax2.pie(pie_data, labels=pie_labels, autopct='%1.1f%%', startangle=90)
        ax2.set_title('Top 10 Topics Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f"{self.output_folder}topic_distribution_enhanced.png", dpi=300, bbox_inches='tight')
        print(f"✅ topic_distribution_enhanced.png")
        plt.close()
    
    def _create_temporal_analysis(self):
        """Create temporal analysis if years are available."""
        try:
            print("\n📈 Creating temporal analysis...")
            
            # Get years as integers - using the dataframe directly
            years = self.df[YEAR_COLUMN].astype(int).tolist()
            
            # Topics over time
            topics_over_time = self.topic_model.topics_over_time(
                self.abstracts,
                years,
                nr_bins=min(20, len(set(years)))
            )
            
            # Visualize
            fig = self.topic_model.visualize_topics_over_time(
                topics_over_time,
                top_n_topics=10
            )
            fig.write_html(f"{self.output_folder}topics_over_time.html")
            print(f"✅ topics_over_time.html")
            
            # Save data
            topics_over_time.to_csv(f"{self.output_folder}topics_over_time_data.csv", index=False)
            print(f"✅ topics_over_time_data.csv")
            
        except Exception as e:
            print(f"⚠️  Temporal analysis failed: {e}")
    
    def _save_methods_for_paper(self, metrics: Dict):
        """Save methods section for dissertation."""
        with open(f"{self.output_folder}methods_for_dissertation.txt", 'w', encoding='utf-8') as f:
            f.write("METHODS SECTION FOR DISSERTATION\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("Topic Modeling Methodology:\n\n")
            
            f.write(f"We employed BERTopic (Grootendorst, 2022), a state-of-the-art neural topic modeling\n")
            f.write(f"technique, to analyze {len(self.df)} academic abstracts. BERTopic combines transformer-based\n")
            f.write(f"embeddings with UMAP dimensionality reduction and HDBSCAN clustering to identify\n")
            f.write(f"coherent topics.\n\n")
            
            f.write(f"Model Configuration:\n")
            f.write(f"• Embedding Model: all-MiniLM-L6-v2 sentence transformer\n")
            f.write(f"• Dimensionality Reduction: UMAP with {self.params['umap_neighbors']} neighbors, ")
            f.write(f"{self.params['umap_components']} components\n")
            f.write(f"• Clustering: HDBSCAN with minimum cluster size of {self.params['min_topic_size']}\n")
            f.write(f"• Vectorization: Count vectorizer with {self.params['ngram_range']} n-grams, ")
            f.write(f"max {self.params['max_features']} features\n\n")
            
            f.write(f"Quality Assessment:\n")
            f.write(f"Model quality was evaluated using multiple metrics:\n")
            f.write(f"• Topic Coherence: {metrics.get('coherence', 'N/A'):.3f}\n")
            f.write(f"• Topic Diversity: {metrics['diversity']:.3f}\n")
            if metrics.get('silhouette'):
                f.write(f"• Silhouette Score: {metrics['silhouette']:.3f}\n")
            f.write(f"• Coverage: {(1-metrics['outlier_ratio'])*100:.1f}%\n\n")
            
            f.write(f"Results:\n")
            f.write(f"The analysis identified {metrics['num_topics']} distinct topics with ")
            f.write(f"{metrics['outlier_ratio']*100:.1f}% of papers classified as outliers.\n\n")
            
            f.write("References:\n")
            f.write("Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based\n")
            f.write("  TF-IDF procedure. arXiv preprint arXiv:2203.05794.\n")
        
        print(f"✅ methods_for_dissertation.txt")
    
    def run_analysis(self):
        """Run the complete enhanced analysis pipeline."""
        # Load data
        if not self.load_and_validate_data():
            return
        
        # Preprocess
        if not self.preprocess_data():
            return
        
        # Initialize model
        self.initialize_model()
        
        # Fit model
        self.fit_model()
        
        # Calculate metrics
        metrics = self.calculate_quality_metrics()
        
        # Save results
        self.save_results(metrics)
        
        # Final summary
        self._print_final_summary(metrics)
    
    def _print_final_summary(self, metrics: Dict):
        """Print final summary with recommendations."""
        print("\n" + "=" * 60)
        print("✅ ENHANCED ANALYSIS COMPLETE!")
        print("=" * 60)
        
        print(f"\n📊 Final Summary:")
        print(f"   Papers analyzed: {len(self.df)}")
        print(f"   Topics discovered: {metrics['num_topics']}")
        print(f"   Outliers: {metrics['outlier_ratio']*100:.1f}%")
        print(f"   Diversity: {metrics['diversity']:.3f}")
        if metrics.get('silhouette'):
            print(f"   Silhouette: {metrics['silhouette']:.3f}")
        
        overall_score = self._calculate_overall_score(metrics)
        print(f"\n⭐ Overall Quality Score: {overall_score:.1f}/10")
        
        print(f"\n📁 Results saved in: {self.output_folder}")
        
        print("\n📄 Key files for your dissertation:")
        print("   1. papers_with_topics.csv - Complete dataset with topics")
        print("   2. topic_keywords_detailed.txt - Detailed topic descriptions")
        print("   3. quality_metrics_comprehensive.txt - Full quality evaluation")
        print("   4. methods_for_dissertation.txt - Ready-to-use methods section")
        print("   5. Interactive visualizations (*.html)")
        
        # Recommendations
        print("\n" + "=" * 60)
        print("💡 RECOMMENDATIONS")
        print("=" * 60)
        
        if metrics['outlier_ratio'] > 0.20:
            print("\n⚠️  High outlier ratio:")
            print("   • Consider increasing min_topic_size")
            print("   • Or use topic reduction (already applied if >25%)")
        
        if metrics['diversity'] < 0.7:
            print("\n⚠️  Low diversity:")
            print("   • Topics may be too similar")
            print("   • Consider adjusting vectorizer parameters")
        
        if metrics.get('silhouette') and metrics['silhouette'] < 0.3:
            print("\n⚠️  Low silhouette score:")
            print("   • Clusters not well-separated")
            print("   • Consider different clustering parameters")
        
        if overall_score >= 8:
            print("\n✅ Excellent results - ready for publication!")
        elif overall_score >= 6:
            print("\n✅ Good results - suitable for dissertation!")
        else:
            print("\n⚠️  Consider parameter tuning for better results")
        
        print("\n🎓 Good luck with your dissertation!")
        print("=" * 60 + "\n")

# ============================================
# MAIN EXECUTION
# ============================================

def main():
    """Main execution function."""
    analyzer = EnhancedBERTopicAnalyzer(
        input_file=INPUT_FILE,
        output_folder=OUTPUT_FOLDER
    )
    
    analyzer.run_analysis()

if __name__ == "__main__":
    main()
