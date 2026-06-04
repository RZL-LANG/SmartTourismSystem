"""
Data Preprocessing Module - Cleaning, Integration, Feature Engineering
"""

import os
import sys

# 获取项目根目录并切换到该目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(PROJECT_ROOT)
print(f"Working directory: {os.getcwd()}")

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import jieba
import json


class DataPreprocessor:
    """Data Preprocessor"""

    def __init__(self):
        self.raw_dir = "./data/raw"
        self.processed_dir = "./data/processed"
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

        # Initialize jieba for Chinese text segmentation
        jieba.initialize()

    def load_data(self):
        """Load raw data"""
        self.attractions = pd.read_csv(f"{self.raw_dir}/real_attractions.csv", encoding='utf-8-sig')
        self.users = pd.read_csv(f"{self.raw_dir}/real_users.csv", encoding='utf-8-sig')
        self.ratings = pd.read_csv(f"{self.raw_dir}/real_ratings.csv", encoding='utf-8-sig')

        print(f"Data loaded: {len(self.attractions)} attractions, {len(self.users)} users, {len(self.ratings)} ratings")

    def clean_attractions(self):
        """Clean attractions data"""
        print("Cleaning attractions data...")

        # Handle missing values
        self.attractions['rating'] = self.attractions['rating'].fillna(4.0)
        self.attractions['rating_count'] = self.attractions['rating_count'].fillna(0)
        self.attractions['description'] = self.attractions['description'].fillna('')
        self.attractions['tags'] = self.attractions['tags'].fillna('')
        self.attractions['price'] = self.attractions['price'].fillna(0)

        # Standardize attraction types
        type_mapping = {
            '自然风光': '自然风光',
            '历史文化': '历史文化',
            '城市体验': '城市体验',
            '娱乐休闲': '娱乐休闲',
            '现代建筑': '现代建筑',
            '科普教育': '科普教育',
            '文化体验': '文化体验'
        }
        self.attractions['type_clean'] = self.attractions['type'].map(type_mapping).fillna('其他')

        # Create derived features
        max_count = self.attractions['rating_count'].max()
        if max_count > 0:
            self.attractions['popularity_score'] = (
                    self.attractions['rating'] * 0.6 +
                    (self.attractions['rating_count'] / max_count) * 0.4
            )
        else:
            self.attractions['popularity_score'] = self.attractions['rating']

        # Price level
        def get_price_level(price):
            if price <= 0: return '免费'
            if price <= 50: return '经济'
            if price <= 150: return '中等'
            return '高端'

        self.attractions['price_level'] = self.attractions['price'].apply(get_price_level)

        # Quality score
        self.attractions['quality_score'] = (
                self.attractions['rating'] * 0.5 +
                np.log1p(self.attractions['rating_count']) / np.log1p(max_count) * 0.3 +
                (1 - self.attractions['price'] / (self.attractions['price'].max() + 1)) * 0.2
        )

        print(f"  Cleaned {len(self.attractions)} attractions")
        return self.attractions

    def clean_users(self):
        """Clean users data"""
        print("Cleaning users data...")

        # Handle outliers
        self.users['age'] = self.users['age'].clip(15, 80)

        # Encode categorical variables
        le_gender = LabelEncoder()
        self.users['gender_code'] = le_gender.fit_transform(self.users['gender'])

        le_occupation = LabelEncoder()
        self.users['occupation_code'] = le_occupation.fit_transform(self.users['occupation'])

        # Age group categorization
        self.users['age_group'] = pd.cut(
            self.users['age'],
            bins=[0, 25, 35, 45, 100],
            labels=['青年', '青壮年', '中年', '中老年']
        )

        # Budget level
        self.users['budget_level'] = pd.cut(
            self.users['travel_budget'],
            bins=[0, 2000, 5000, 10000, 100000],
            labels=['低', '中', '高', '豪华']
        )

        print(f"  Cleaned {len(self.users)} users")
        return self.users

    def extract_text_features(self):
        """Extract text features using TF-IDF"""
        print("Extracting text features...")

        # Combine text fields
        self.attractions['text_corpus'] = (
                self.attractions['name'].fillna('') + ' ' +
                self.attractions['tags'].fillna('') + ' ' +
                self.attractions['description'].fillna('')
        )

        # Chinese word segmentation
        def tokenize(text):
            words = jieba.lcut(str(text))
            # Filter stop words and short words
            words = [w for w in words if len(w) > 1 and not w.isdigit()]
            return ' '.join(words)

        self.attractions['tokenized_text'] = self.attractions['text_corpus'].apply(tokenize)

        # TF-IDF vectorization
        tfidf = TfidfVectorizer(max_features=100, min_df=1, max_df=0.9)
        text_features = tfidf.fit_transform(self.attractions['tokenized_text'])

        # Save feature matrix
        np.save(f"{self.processed_dir}/text_features.npy", text_features.toarray())

        # Save TF-IDF model
        import pickle
        with open(f"{self.processed_dir}/tfidf_model.pkl", 'wb') as f:
            pickle.dump(tfidf, f)

        print(f"  Extracted {text_features.shape[1]} text features")
        return text_features, tfidf

    def build_user_item_matrix(self):
        """Build user-item rating matrix"""
        print("Building user-item matrix...")

        user_item_matrix = self.ratings.pivot_table(
            index='user_id',
            columns='attraction_id',
            values='rating',
            fill_value=0
        )

        # Calculate sparsity
        total_cells = user_item_matrix.shape[0] * user_item_matrix.shape[1]
        if total_cells > 0:
            sparsity = 1 - (len(self.ratings) / total_cells)
            print(f"  Matrix shape: {user_item_matrix.shape}")
            print(f"  Sparsity: {sparsity:.2%}")

        # Save
        user_item_matrix.to_csv(f"{self.processed_dir}/user_item_matrix.csv")

        return user_item_matrix

    def generate_statistics(self):
        """Generate dataset statistics"""
        print("Generating statistics...")

        stats = {
            'total_users': len(self.users),
            'total_attractions': len(self.attractions),
            'total_ratings': len(self.ratings),
            'avg_rating': float(self.ratings['rating'].mean()) if len(self.ratings) > 0 else 0,
            'rating_std': float(self.ratings['rating'].std()) if len(self.ratings) > 0 else 0,
            'user_avg_ratings': float(self.ratings.groupby('user_id').size().mean()) if len(self.ratings) > 0 else 0,
            'item_avg_ratings': float(self.ratings.groupby('attraction_id').size().mean()) if len(
                self.ratings) > 0 else 0,
            'type_distribution': self.attractions['type_clean'].value_counts().to_dict(),
            'age_distribution': self.users['age_group'].value_counts().to_dict()
        }

        if len(self.ratings) > 0:
            stats['rating_distribution'] = self.ratings['rating'].value_counts().sort_index().to_dict()

        with open(f"{self.processed_dir}/statistics.json", 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        print("  Statistics saved")
        return stats

    def run_pipeline(self):
        """Run complete preprocessing pipeline"""
        print("=" * 60)
        print("DATA PREPROCESSING STARTED")
        print("=" * 60)

        self.load_data()
        self.clean_attractions()
        self.clean_users()
        text_features, tfidf = self.extract_text_features()
        user_item_matrix = self.build_user_item_matrix()
        stats = self.generate_statistics()

        # Save cleaned data
        self.attractions.to_csv(f"{self.processed_dir}/attractions_clean.csv", index=False, encoding='utf-8-sig')
        self.users.to_csv(f"{self.processed_dir}/users_clean.csv", index=False, encoding='utf-8-sig')
        self.ratings.to_csv(f"{self.processed_dir}/ratings_clean.csv", index=False, encoding='utf-8-sig')

        print("\n" + "=" * 60)
        print("DATA PREPROCESSING COMPLETED")
        print("=" * 60)
        print(f"Attractions: {len(self.attractions)}")
        print(f"Users: {len(self.users)}")
        print(f"Ratings: {len(self.ratings)}")
        print(f"Average rating: {stats['avg_rating']:.2f}")

        return stats


def main():
    preprocessor = DataPreprocessor()
    stats = preprocessor.run_pipeline()


if __name__ == "__main__":
    main()