"""
Download and prepare scholarship data from Kaggle and other sources.
"""
import os
import json
import logging
from pathlib import Path
from typing import List, Optional
import urllib.request
import zipfile
import subprocess

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class ScholarshipDataDownloader:
    """Download and prepare scholarship data for training."""
    
    # Public scholarship datasets
    KAGGLE_DATASETS = [
        'umairtalha/scholarships_dataset',  # Main scholarships dataset
    ]
    
    PUBLIC_SOURCES = [
        {
            'name': 'Scholarships Dataset (HuggingFace)',
            'url': 'https://huggingface.co/datasets/UmairT/scholarships_dataset/resolve/main/scholarships_data.csv',
            'filename': 'scholarships_hf.csv',
        },
    ]
    
    def __init__(self, data_dir: Path = None):
        """
        Initialize downloader.
        
        Args:
            data_dir: Directory to store downloaded data
        """
        if data_dir is None:
            # Use project data directory
            data_dir = Path(__file__).parent.parent.parent / 'data' / 'external'
        
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def download_from_kaggle(self) -> Optional[pd.DataFrame]:
        """
        Download scholarship data from Kaggle.
        Requires kaggle API credentials to be configured.
        
        Returns:
            DataFrame with scholarship data or None if failed
        """
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            
            # Initialize Kaggle API
            api = KaggleApi()
            api.authenticate()
            
            logger.info("Authenticated with Kaggle API")
            
            # Download datasets
            for dataset in self.KAGGLE_DATASETS:
                try:
                    logger.info(f"Downloading {dataset} from Kaggle...")
                    api.dataset_download_files(
                        dataset,
                        path=str(self.data_dir),
                        unzip=True
                    )
                    logger.info(f"Successfully downloaded {dataset}")
                except Exception as e:
                    logger.warning(f"Failed to download {dataset}: {e}")
            
            # Load the CSV file
            csv_files = list(self.data_dir.glob('*.csv'))
            if csv_files:
                df = pd.read_csv(csv_files[0])
                logger.info(f"Loaded {len(df)} scholarship records")
                return df
        
        except ImportError:
            logger.warning("kaggle library not installed or not configured")
            logger.info("To use Kaggle API, install: pip install kaggle")
            logger.info("Then configure: https://github.com/Kaggle/kaggle-api")
        except Exception as e:
            logger.error(f"Kaggle download failed: {e}")
        
        return None
    
    def download_from_public_sources(self) -> Optional[pd.DataFrame]:
        """
        Download scholarship data from public sources (no API key needed).
        
        Returns:
            DataFrame with scholarship data or None if failed
        """
        dfs = []
        
        for source in self.PUBLIC_SOURCES:
            try:
                logger.info(f"Downloading from {source['name']}...")
                
                filepath = self.data_dir / source['filename']
                
                # Download file
                urllib.request.urlretrieve(source['url'], filepath)
                logger.info(f"Downloaded to {filepath}")
                
                # Load CSV
                df = pd.read_csv(filepath)
                logger.info(f"Loaded {len(df)} records from {source['name']}")
                dfs.append(df)
            
            except Exception as e:
                logger.warning(f"Failed to download from {source['name']}: {e}")
        
        if dfs:
            # Combine dataframes
            combined_df = pd.concat(dfs, ignore_index=True)
            # Remove duplicates
            combined_df = combined_df.drop_duplicates(subset=['title'] if 'title' in combined_df.columns else None)
            logger.info(f"Combined {len(combined_df)} unique scholarship records")
            return combined_df
        
        return None
    
    def prepare_training_data(
        self,
        df: pd.DataFrame,
        output_path: Optional[Path] = None,
        fraud_ratio: float = 0.25
    ) -> pd.DataFrame:
        """
        Prepare scholarship data for training by generating synthetic fraud examples.
        
        Args:
            df: Scholarship DataFrame
            output_path: Path to save prepared data
            fraud_ratio: Ratio of fraudulent examples to generate
            
        Returns:
            DataFrame with genuine and synthetic fraud examples
        """
        logger.info(f"Preparing {len(df)} scholarships for training")
        
        training_data = []
        
        # Add genuine examples
        for idx, row in df.iterrows():
            training_data.append({
                'title': row.get('title', f'Scholarship {idx}'),
                'funds': row.get('funds', 'Unknown'),
                'degrees': row.get('degrees', 'Unknown'),
                'location': row.get('location', 'Unknown'),
                'url': row.get('url', 'https://example.com'),
                'description': row.get('description', ''),
                'label': 'genuine',
                'source': 'kaggle',
            })
        
        # Generate synthetic fraudulent examples
        num_frauds = int(len(df) * fraud_ratio)
        logger.info(f"Generating {num_frauds} synthetic fraud examples")
        
        fraud_templates = [
            {
                'title': lambda: f"URGENT: {np.random.choice(['Free', 'Easy', 'Quick'])} ${np.random.randint(1000, 100000)} Scholarship!",
                'funds': lambda: f"${np.random.randint(1000, 500000)}",
                'degrees': lambda: 'Any',
                'location': lambda: np.random.choice(['Nigeria', 'Unknown', 'International']),
                'url': lambda: f"https://scam-{np.random.randint(1000, 9999)}.com",
                'description': lambda: "No requirements needed! Contact via Western Union only!",
                'label': 'fake',
                'source': 'synthetic',
            },
            {
                'title': lambda: f"{np.random.choice(['Prince', 'Dr.', 'Prof.'])} {np.random.choice(['Scholarship', 'Grant', 'Award'])} - GUARANTEED",
                'funds': lambda: f"${np.random.randint(100000, 1000000)}",
                'degrees': lambda: 'Any Level',
                'location': lambda: 'Online Only',
                'url': lambda: f"https://questionable-{np.random.randint(1000, 9999)}.biz",
                'description': lambda: "Limited time offer! Send registration fee to receive funds immediately!",
                'label': 'fake',
                'source': 'synthetic',
            },
            {
                'title': lambda: f"Fake {df.iloc[np.random.randint(0, len(df))].get('title', 'Scholarship')} - CLONE",
                'funds': lambda: df.iloc[np.random.randint(0, len(df))].get('funds', 'Unknown'),
                'degrees': lambda: df.iloc[np.random.randint(0, len(df))].get('degrees', 'Any'),
                'location': lambda: 'Spoofed Location',
                'url': lambda: 'https://similar-sounding-domain.com',
                'description': lambda: 'Copy of legitimate scholarship with slight name changes',
                'label': 'fake',
                'source': 'synthetic',
            },
        ]
        
        for i in range(num_frauds):
            template = np.random.choice(fraud_templates)
            fraud_example = {
                'title': template['title'](),
                'funds': template['funds'](),
                'degrees': template['degrees'](),
                'location': template['location'](),
                'url': template['url'](),
                'description': template['description'](),
                'label': 'fake',
                'source': 'synthetic',
            }
            training_data.append(fraud_example)
        
        # Generate suspicious examples (borderline cases)
        num_suspicious = int(len(df) * 0.15)
        logger.info(f"Generating {num_suspicious} suspicious examples")
        
        for i in range(num_suspicious):
            original = df.iloc[np.random.randint(0, len(df))]
            suspicious_example = {
                'title': f"UNOFFICIAL: {original.get('title', 'Scholarship')}",
                'funds': f"Varies - {original.get('funds', 'Unknown')}",
                'degrees': original.get('degrees', 'Unknown'),
                'location': f"Unknown - {original.get('location', '')}",
                'url': 'https://mirror-or-cache-site.com',
                'description': 'Suspicious mirror of scholarship information',
                'label': 'suspicious',
                'source': 'synthetic',
            }
            training_data.append(suspicious_example)
        
        # Convert to DataFrame
        training_df = pd.DataFrame(training_data)
        logger.info(f"Created training dataset with {len(training_df)} examples")
        logger.info(f"Label distribution: {training_df['label'].value_counts().to_dict()}")
        
        # Save if output path provided
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            training_df.to_csv(output_path, index=False)
            logger.info(f"Saved training data to {output_path}")
        
        return training_df
    
    def get_sample_scholarships(self, num_samples: int = 10) -> List[dict]:
        """
        Get sample scholarship records for testing.
        
        Args:
            num_samples: Number of samples to return
            
        Returns:
            List of scholarship dictionaries
        """
        sample_scholarships = [
            {
                'title': 'Fulbright Scholarship',
                'organization': 'United States Department of State',
                'amount': '$50000',
                'currency': 'USD',
                'deadline': 'October 15, 2026',
                'eligibility': ['Bachelor\'s degree', 'English proficiency', 'US citizenship not required'],
                'fields': ['All fields'],
                'url': 'https://fulbright.state.gov',
                'email': 'contact@fulbright.state.gov',
                'description': 'Prestigious scholarship for international students studying in the US',
                'label': 'genuine',
            },
            {
                'title': 'Rhodes Scholarship',
                'organization': 'University of Oxford',
                'amount': 'Full tuition + living expenses',
                'currency': 'GBP',
                'deadline': 'September 1, 2026',
                'eligibility': ['Age 18-24', 'Bachelor\'s degree', 'Academic excellence'],
                'fields': ['All fields'],
                'url': 'https://www.rhodeshouse.ox.ac.uk',
                'email': 'info@rhodeshouse.ox.ac.uk',
                'description': 'World\'s oldest international scholarship',
                'label': 'genuine',
            },
            {
                'title': 'Google Cloud Scholarship',
                'organization': 'Google',
                'amount': '$10000 per year',
                'currency': 'USD',
                'deadline': 'June 30, 2026',
                'eligibility': ['Enrolled in college', 'Interest in cloud technology'],
                'fields': ['Computer Science', 'Information Technology'],
                'url': 'https://grow.google/scholarships',
                'email': 'scholarships@google.com',
                'description': 'Scholarship for underrepresented students in tech',
                'label': 'genuine',
            },
        ]
        
        return sample_scholarships[:num_samples]


def download_and_prepare_scholarship_data(
    data_dir: Optional[Path] = None,
    use_kaggle: bool = False,
    output_file: Optional[Path] = None
) -> pd.DataFrame:
    """
    Download and prepare scholarship data for training.
    
    Args:
        data_dir: Directory to store data
        use_kaggle: Try to use Kaggle API (requires credentials)
        output_file: Path to save prepared training data
        
    Returns:
        DataFrame with prepared training data
    """
    downloader = ScholarshipDataDownloader(data_dir=data_dir)
    
    # Try downloading data
    df = None
    
    if use_kaggle:
        logger.info("Attempting Kaggle download...")
        df = downloader.download_from_kaggle()
    
    if df is None:
        logger.info("Attempting public sources download...")
        df = downloader.download_from_public_sources()
    
    if df is None:
        logger.warning("Could not download real data, generating sample data")
        # Generate sample data if download fails
        sample_scholarships = downloader.get_sample_scholarships(num_samples=100)
        df = pd.DataFrame(sample_scholarships)
    
    # Prepare for training
    training_df = downloader.prepare_training_data(df, output_path=output_file)
    
    return training_df


if __name__ == '__main__':
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Download and prepare data
    print("Downloading scholarship data...")
    training_data = download_and_prepare_scholarship_data(
        use_kaggle=False,  # Set to True if you have Kaggle credentials
        output_file=Path('data/training/scholarship_training_data.csv')
    )
    
    print(f"\nDataset shape: {training_data.shape}")
    print(f"\nLabel distribution:\n{training_data['label'].value_counts()}")
    print(f"\nFirst few records:\n{training_data.head()}")
