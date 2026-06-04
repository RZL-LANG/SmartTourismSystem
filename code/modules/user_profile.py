"""
User Profile Module - Build user interest models
"""

import os
import sys

# 获取项目根目录并切换到该目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(PROJECT_ROOT)
print(f"Working directory: {os.getcwd()}")

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import json


class UserProfileBuilder:
    """User Profile Builder"""

    def __init__(self):
        self.data_dir = "./data/processed"
        self.load_data()

    def load_data(self):
        """Load processed data"""
        self.users = pd.read_csv(f"{self.data_dir}/users_clean.csv", encoding='utf-8-sig')
        self.ratings = pd.read_csv(f"{self.data_dir}/ratings_clean.csv", encoding='utf-8-sig')
        self.attractions = pd.read_csv(f"{self.data_dir}/attractions_clean.csv", encoding='utf-8-sig')

        print(f"Loaded data: {len(self.users)} users, {len(self.attractions)} attractions, {len(self.ratings)} ratings")

    def calculate_behavior_features(self):
        """Calculate user behavior features"""
        print("Calculating behavior features...")

        # Rating statistics
        rating_stats = self.ratings.groupby('user_id').agg({
            'rating': ['mean', 'std', 'count']
        }).round(2)
        rating_stats.columns = ['avg_rating', 'rating_std', 'rating_count']

        # Type preferences (average rating per attraction type)
        ratings_with_type = self.ratings.merge(
            self.attractions[['id', 'type_clean']],
            left_on='attraction_id',
            right_on='id'
        )

        type_preferences = ratings_with_type.groupby(['user_id', 'type_clean'])['rating'].mean().unstack(fill_value=0)
        type_preferences.columns = [f'pref_{col}' for col in type_preferences.columns]

        # Combine all features
        features = self.users[['user_id', 'age', 'gender_code', 'occupation_code',
                               'travel_budget', 'preference_type']].copy()
        features = features.merge(rating_stats, on='user_id', how='left')
        features = features.merge(type_preferences, on='user_id', how='left')

        # Fill missing values
        features = features.fillna(0)

        print(f"  Calculated {len(features.columns)} features for {len(features)} users")
        return features

    def calculate_preference_vector(self):
        """Calculate user preference vector based on rating history"""
        print("Calculating preference vectors...")

        # Get unique attraction types
        unique_types = self.attractions['type_clean'].unique()
        type_list = sorted(unique_types)

        # Create type mapping dictionary
        type_to_idx = {t: i for i, t in enumerate(type_list)}
        n_types = len(type_list)

        user_vectors = {}

        for user_id in self.users['user_id'].unique():
            user_ratings = self.ratings[self.ratings['user_id'] == user_id]

            if len(user_ratings) == 0:
                user_vectors[user_id] = np.zeros(n_types)
                continue

            # Weighted average (higher rating = higher weight)
            weighted_vec = np.zeros(n_types)
            total_weight = 0

            for _, rating in user_ratings.iterrows():
                aid = rating['attraction_id']
                score = rating['rating']

                # Get the type of this attraction
                attraction_type = self.attractions[self.attractions['id'] == aid]['type_clean'].values
                if len(attraction_type) > 0:
                    type_name = attraction_type[0]
                    if type_name in type_to_idx:
                        idx = type_to_idx[type_name]
                        weight = (score - 1) / 4  # Normalize weight between 0-1
                        weighted_vec[idx] += weight
                        total_weight += weight

            if total_weight > 0:
                user_vector = weighted_vec / total_weight
            else:
                user_vector = weighted_vec

            user_vectors[user_id] = user_vector

        return user_vectors, type_list

    def cluster_users(self, features, n_clusters=5):
        """Cluster users into groups"""
        print(f"Clustering users into {n_clusters} groups...")

        # Select features for clustering
        cluster_features = ['age', 'travel_budget', 'avg_rating', 'rating_count']
        pref_cols = [col for col in features.columns if col.startswith('pref_')]
        cluster_features.extend(pref_cols[:3])  # Use top 3 preference features

        # Filter only existing columns
        existing_features = [f for f in cluster_features if f in features.columns]

        X = features[existing_features].fillna(0).values

        # Normalize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # KMeans clustering
        kmeans = KMeans(n_clusters=min(n_clusters, len(X)), random_state=42, n_init=10)
        features['cluster'] = kmeans.fit_predict(X_scaled)

        # Analyze each cluster
        cluster_profiles = {}
        for cluster_id in range(n_clusters):
            cluster_data = features[features['cluster'] == cluster_id]

            if len(cluster_data) == 0:
                continue

            # Find top preferences for this cluster
            if len(pref_cols) > 0:
                existing_pref_cols = [p for p in pref_cols if p in cluster_data.columns]
                if existing_pref_cols:
                    pref_cols_values = cluster_data[existing_pref_cols].mean()
                    top_prefs = pref_cols_values.nlargest(2).index.tolist()
                    top_prefs = [p.replace('pref_', '') for p in top_prefs]
                else:
                    top_prefs = []
            else:
                top_prefs = []

            cluster_profiles[cluster_id] = {
                'size': int(len(cluster_data)),
                'avg_age': float(cluster_data['age'].mean()),
                'avg_budget': float(cluster_data['travel_budget'].mean()),
                'avg_rating': float(cluster_data['avg_rating'].mean()),
                'top_preferences': top_prefs,
                'description': self._describe_cluster(cluster_data['age'].mean())
            }

        print(f"  Clustering complete")
        return features, cluster_profiles

    def _describe_cluster(self, avg_age):
        """Generate cluster description"""
        if avg_age < 30:
            return "Young travelers (age <30)"
        elif avg_age < 45:
            return "Middle-aged travelers (age 30-45)"
        else:
            return "Senior travelers (age >45)"

    def build_user_profiles(self):
        """Build complete user profiles"""
        print("=" * 60)
        print("USER PROFILE BUILDING STARTED")
        print("=" * 60)

        # Calculate behavior features
        behavior_features = self.calculate_behavior_features()

        # Calculate preference vectors
        user_vectors, type_names = self.calculate_preference_vector()

        # Cluster users
        user_features, cluster_profiles = self.cluster_users(behavior_features)

        # Generate final profiles
        profiles = []

        for _, row in user_features.iterrows():
            user_id = row['user_id']

            profile = {
                'user_id': user_id,
                'demographic': {
                    'age': int(row['age']),
                    'gender': 'Male' if row['gender_code'] == 0 else 'Female',
                    'occupation_code': int(row['occupation_code']),
                    'budget': int(row['travel_budget'])
                },
                'behavior': {
                    'avg_rating': float(row['avg_rating']),
                    'rating_std': float(row['rating_std']),
                    'total_ratings': int(row['rating_count'])
                },
                'preference_vector': user_vectors.get(user_id, [0] * len(type_names)).tolist(),
                'cluster_id': int(row['cluster']),
                'reported_preference': row['preference_type']
            }

            profiles.append(profile)

        # Save profiles
        with open(f"{self.data_dir}/user_profiles.json", 'w', encoding='utf-8') as f:
            json.dump(profiles, f, ensure_ascii=False, indent=2)

        # Save cluster information
        with open(f"{self.data_dir}/cluster_profiles.json", 'w', encoding='utf-8') as f:
            json.dump(cluster_profiles, f, ensure_ascii=False, indent=2)

        print(f"\nBuilt {len(profiles)} user profiles")
        print("\nCluster distribution:")
        for cid, profile in cluster_profiles.items():
            print(f"  Cluster {cid}: {profile['size']} users - {profile['description']}")

        return profiles, cluster_profiles


def main():
    builder = UserProfileBuilder()
    profiles, clusters = builder.build_user_profiles()


if __name__ == "__main__":
    main()