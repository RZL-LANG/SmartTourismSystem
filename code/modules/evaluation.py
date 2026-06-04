"""
Evaluation Module - Quantitatively evaluate recommendation algorithms
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os


class Evaluator:
    """Recommendation System Evaluator"""

    def __init__(self):
        self.data_dir = "./data/processed"
        self.load_data()

    def load_data(self):
        """Load data"""
        self.ratings = pd.read_csv(f"{self.data_dir}/ratings_clean.csv")
        self.attractions = pd.read_csv(f"{self.data_dir}/attractions_clean.csv")
        self.users = pd.read_csv(f"{self.data_dir}/users_clean.csv")

        print(f"Loaded evaluation data: {len(self.ratings)} ratings")

    def split_data(self, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        train, test = train_test_split(
            self.ratings,
            test_size=test_size,
            random_state=random_state,
            stratify=self.ratings['user_id']
        )

        print(f"Train set: {len(train)} ratings")
        print(f"Test set: {len(test)} ratings")

        return train, test

    def evaluate_collaborative_filtering(self, train, test):
        """Evaluate collaborative filtering"""
        print("\nEvaluating Collaborative Filtering...")

        # Build user-item matrix from train set
        train_matrix = train.pivot_table(
            index='user_id',
            columns='attraction_id',
            values='rating',
            fill_value=0
        )

        # Simple baseline: predict using user average
        user_means = train.groupby('user_id')['rating'].mean()

        predictions = []
        actuals = []

        for _, row in test.iterrows():
            user_id = row['user_id']
            pred = user_means.get(user_id, 3.0)
            predictions.append(pred)
            actuals.append(row['rating'])

        mse = mean_squared_error(actuals, predictions)
        mae = mean_absolute_error(actuals, predictions)
        rmse = np.sqrt(mse)

        print(f"  User Average Baseline:")
        print(f"    RMSE: {rmse:.4f}")
        print(f"    MAE: {mae:.4f}")

        return {'rmse': rmse, 'mae': mae, 'method': 'Collaborative Filtering'}

    def evaluate_content_based(self, train, test):
        """Evaluate content-based recommendation"""
        print("\nEvaluating Content-Based...")

        # Build item profiles
        from sklearn.feature_extraction.text import TfidfVectorizer
        import jieba

        # Prepare text data
        def tokenize(text):
            words = jieba.lcut(str(text))
            return ' '.join([w for w in words if len(w) > 1])

        attractions_text = self.attractions['name'] + ' ' + self.attractions['tags']
        attractions_text = attractions_text.apply(tokenize)

        tfidf = TfidfVectorizer(max_features=50)
        item_features = tfidf.fit_transform(attractions_text)

        # Build user profiles from train set
        user_profiles = {}
        for user_id in train['user_id'].unique():
            user_ratings = train[train['user_id'] == user_id]
            if len(user_ratings) == 0:
                continue

            # Weighted average of items rated by user
            profile = np.zeros(item_features.shape[1])
            total_weight = 0

            for _, rating in user_ratings.iterrows():
                item_id = rating['attraction_id']
                item_idx = self.attractions[self.attractions['id'] == item_id].index
                if len(item_idx) > 0:
                    weight = (rating['rating'] - 1) / 4
                    profile += item_features[item_idx[0]].toarray()[0] * weight
                    total_weight += weight

            if total_weight > 0:
                profile /= total_weight
            user_profiles[user_id] = profile

        # Predict ratings
        from sklearn.metrics.pairwise import cosine_similarity

        predictions = []
        actuals = []

        for _, row in test.iterrows():
            user_id = row['user_id']
            item_id = row['attraction_id']

            if user_id not in user_profiles:
                predictions.append(3.0)
                actuals.append(row['rating'])
                continue

            item_idx = self.attractions[self.attractions['id'] == item_id].index
            if len(item_idx) == 0:
                predictions.append(3.0)
                actuals.append(row['rating'])
                continue

            similarity = cosine_similarity(
                [user_profiles[user_id]],
                item_features[item_idx[0]].toarray()
            )[0][0]

            # Convert similarity (0-1) to rating (1-5)
            pred_rating = 1 + similarity * 4
            predictions.append(pred_rating)
            actuals.append(row['rating'])

        mse = mean_squared_error(actuals, predictions)
        mae = mean_absolute_error(actuals, predictions)
        rmse = np.sqrt(mse)

        print(f"  Content-Based:")
        print(f"    RMSE: {rmse:.4f}")
        print(f"    MAE: {mae:.4f}")

        return {'rmse': rmse, 'mae': mae, 'method': 'Content-Based'}

    def evaluate_hybrid(self, train, test, cf_weight=0.5):
        """Evaluate hybrid approach"""
        print("\nEvaluating Hybrid (CF + CB)...")

        # Get individual predictions
        # Simplified hybrid: weighted average of user average and content-based
        user_means = train.groupby('user_id')['rating'].mean()

        # Build content features (simplified)
        from sklearn.feature_extraction.text import TfidfVectorizer
        import jieba

        def tokenize(text):
            words = jieba.lcut(str(text))
            return ' '.join([w for w in words if len(w) > 1])

        attractions_text = self.attractions['name'] + ' ' + self.attractions['tags']
        attractions_text = attractions_text.apply(tokenize)

        tfidf = TfidfVectorizer(max_features=50)
        item_features = tfidf.fit_transform(attractions_text)

        # Build user content profiles
        user_content_profiles = {}
        for user_id in train['user_id'].unique():
            user_ratings = train[train['user_id'] == user_id]
            if len(user_ratings) == 0:
                continue

            profile = np.zeros(item_features.shape[1])
            total_weight = 0

            for _, rating in user_ratings.iterrows():
                item_id = rating['attraction_id']
                item_idx = self.attractions[self.attractions['id'] == item_id].index
                if len(item_idx) > 0:
                    weight = (rating['rating'] - 1) / 4
                    profile += item_features[item_idx[0]].toarray()[0] * weight
                    total_weight += weight

            if total_weight > 0:
                profile /= total_weight
            user_content_profiles[user_id] = profile

        from sklearn.metrics.pairwise import cosine_similarity

        predictions = []
        actuals = []

        for _, row in test.iterrows():
            user_id = row['user_id']
            item_id = row['attraction_id']

            # CF prediction (user average)
            cf_pred = user_means.get(user_id, 3.0)

            # CB prediction
            if user_id in user_content_profiles:
                item_idx = self.attractions[self.attractions['id'] == item_id].index
                if len(item_idx) > 0:
                    similarity = cosine_similarity(
                        [user_content_profiles[user_id]],
                        item_features[item_idx[0]].toarray()
                    )[0][0]
                    cb_pred = 1 + similarity * 4
                else:
                    cb_pred = 3.0
            else:
                cb_pred = 3.0

            # Hybrid prediction
            pred = cf_weight * cf_pred + (1 - cf_weight) * cb_pred
            predictions.append(pred)
            actuals.append(row['rating'])

        mse = mean_squared_error(actuals, predictions)
        mae = mean_absolute_error(actuals, predictions)
        rmse = np.sqrt(mse)

        print(f"  Hybrid (CF weight={cf_weight}):")
        print(f"    RMSE: {rmse:.4f}")
        print(f"    MAE: {mae:.4f}")

        return {'rmse': rmse, 'mae': mae, 'method': f'Hybrid (CF={cf_weight})'}

    def run_all_evaluations(self):
        """Run all evaluation methods"""
        print("=" * 60)
        print("RECOMMENDATION SYSTEM EVALUATION")
        print("=" * 60)

        # Split data
        train, test = self.split_data(test_size=0.2)

        # Evaluate different methods
        results = []

        # Method 1: Collaborative Filtering (User Average Baseline)
        results.append(self.evaluate_collaborative_filtering(train, test))

        # Method 2: Content-Based
        results.append(self.evaluate_content_based(train, test))

        # Method 3: Hybrid with different weights
        for weight in [0.3, 0.5, 0.7]:
            results.append(self.evaluate_hybrid(train, test, cf_weight=weight))

        # Create results DataFrame
        results_df = pd.DataFrame(results)

        # Save results
        results_df.to_csv(f"{self.data_dir}/evaluation_results.csv", index=False)

        # Print summary
        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        print(results_df.to_string(index=False))

        # Create visualization
        self.plot_results(results_df)

        return results_df

    def plot_results(self, results_df):
        """Create evaluation visualization"""
        plt.figure(figsize=(12, 5))

        # RMSE comparison
        plt.subplot(1, 2, 1)
        bars = plt.bar(results_df['method'], results_df['rmse'])
        plt.title('RMSE Comparison Across Methods')
        plt.ylabel('RMSE (lower is better)')
        plt.xticks(rotation=45, ha='right')
        for bar, val in zip(bars, results_df['rmse']):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.3f}', ha='center', va='bottom')

        # MAE comparison
        plt.subplot(1, 2, 2)
        bars = plt.bar(results_df['method'], results_df['mae'])
        plt.title('MAE Comparison Across Methods')
        plt.ylabel('MAE (lower is better)')
        plt.xticks(rotation=45, ha='right')
        for bar, val in zip(bars, results_df['mae']):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(f"{self.data_dir}/evaluation_plot.png", dpi=150, bbox_inches='tight')
        plt.show()

        print(f"\nEvaluation plot saved to {self.data_dir}/evaluation_plot.png")


def main():
    evaluator = Evaluator()
    results = evaluator.run_all_evaluations()


if __name__ == "__main__":
    main()