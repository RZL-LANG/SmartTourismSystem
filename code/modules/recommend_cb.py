"""
Content-Based Recommendation Module
"""

import os
import sys

# 获取项目根目录并切换到该目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(PROJECT_ROOT)
print(f"Working directory: {os.getcwd()}")

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import json


class ContentBasedRecommender:
    """Content-Based Recommender"""

    def __init__(self):
        self.data_dir = "./data/processed"
        self.load_data()

    def load_data(self):
        """Load data and models"""
        self.attractions = pd.read_csv(f"{self.data_dir}/attractions_clean.csv", encoding='utf-8-sig')
        self.ratings = pd.read_csv(f"{self.data_dir}/ratings_clean.csv", encoding='utf-8-sig')
        self.users = pd.read_csv(f"{self.data_dir}/users_clean.csv", encoding='utf-8-sig')

        # Load text features
        self.text_features = np.load(f"{self.data_dir}/text_features.npy")

        # Load TF-IDF model
        with open(f"{self.data_dir}/tfidf_model.pkl", 'rb') as f:
            self.tfidf = pickle.load(f)

        print(f"Loaded CB data: {len(self.attractions)} attractions, {len(self.users)} users")
        print(f"  Text features shape: {self.text_features.shape}")

    def build_item_profiles(self):
        """Build item profiles using text features and metadata"""
        print("Building item profiles...")

        # Use text features as item profile
        self.item_profiles = self.text_features

        # Also add metadata features (type, price level, etc.)
        type_dummies = pd.get_dummies(self.attractions['type_clean'])
        price_dummies = pd.get_dummies(self.attractions['price_level'])

        # Combine features
        self.metadata_features = np.hstack([
            type_dummies.values,
            price_dummies.values,
            self.attractions[['rating', 'popularity_score']].values
        ])

        # Normalize metadata features
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        self.metadata_features = scaler.fit_transform(self.metadata_features)

        print(f"  Item profiles built")

    def get_user_profile_from_history(self, user_id):
        """Build user profile from rating history"""
        user_ratings = self.ratings[self.ratings['user_id'] == user_id]

        if len(user_ratings) == 0:
            return None

        # Get items rated by user
        rated_items = []
        weights = []

        for _, rating in user_ratings.iterrows():
            item_id = rating['attraction_id']
            score = rating['rating']

            # Find item index
            item_indices = self.attractions[self.attractions['id'] == item_id].index
            if len(item_indices) > 0:
                item_idx = item_indices[0]
                rated_items.append(item_idx)
                # Weight by rating (higher rating = higher weight)
                weights.append((score - 1) / 4)  # Normalize to 0-1

        if not rated_items:
            return None

        # Weighted average of item features
        weights = np.array(weights).reshape(-1, 1)
        item_features = self.item_profiles[rated_items]

        # Weighted average for text features
        user_text_profile = np.average(item_features, axis=0, weights=weights.flatten())

        # Weighted average for metadata features
        metadata_features = self.metadata_features[rated_items]
        user_metadata_profile = np.average(metadata_features, axis=0, weights=weights.flatten())

        # Combine
        user_profile = np.concatenate([user_text_profile, user_metadata_profile])

        return user_profile

    def recommend(self, user_id, n_recommendations=10):
        """Generate content-based recommendations"""
        # Get user profile
        user_profile = self.get_user_profile_from_history(user_id)

        if user_profile is None:
            # If user has no history, recommend popular items
            return self.recommend_popular(n_recommendations)

        # Get user's already rated items
        rated_items = set(self.ratings[self.ratings['user_id'] == user_id]['attraction_id'].tolist())

        # Calculate similarity between user profile and all items
        similarities = []

        for idx in range(len(self.attractions)):
            item_id = self.attractions.iloc[idx]['id']

            if item_id in rated_items:
                similarities.append(-1)  # Skip already rated
                continue

            # Combine text and metadata features
            item_profile = np.concatenate([
                self.item_profiles[idx],
                self.metadata_features[idx]
            ])

            # Calculate cosine similarity
            similarity = cosine_similarity([user_profile], [item_profile])[0][0]
            similarities.append(similarity)

        # Get top N items
        top_indices = np.argsort(similarities)[::-1][:n_recommendations]

        recommendations = []
        for idx in top_indices:
            if similarities[idx] >= 0:
                attraction = self.attractions.iloc[idx].to_dict()
                attraction['score'] = float(similarities[idx])
                attraction['method'] = 'Content-Based'
                recommendations.append(attraction)

        return recommendations

    def recommend_popular(self, n_recommendations=10):
        """Recommend popular attractions (fallback for new users)"""
        popular = self.attractions.nlargest(n_recommendations, 'popularity_score')

        recommendations = []
        for _, attraction in popular.iterrows():
            rec = attraction.to_dict()
            rec['score'] = float(rec['popularity_score'])
            rec['method'] = 'Popular (Fallback)'
            recommendations.append(rec)

        return recommendations


def main():
    cb = ContentBasedRecommender()
    cb.build_item_profiles()

    # Test recommendations
    test_user = cb.users['user_id'].iloc[0]
    print(f"\nRecommendations for {test_user}:")
    recs = cb.recommend(test_user, 5)
    for i, rec in enumerate(recs, 1):
        print(f"  {i}. {rec['name']} - Score: {rec['score']:.3f}")


if __name__ == "__main__":
    main()