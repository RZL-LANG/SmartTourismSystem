"""
Smart Tourism Recommendation System
Main Entry Point - Complete Pipeline
"""

import sys
import os
import pandas as pd

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.data_collection import RealTourismDataCollector
from modules.data_preprocessing import DataPreprocessor
from modules.user_profile import UserProfileBuilder
from modules.recommend_cf import CollaborativeFiltering
from modules.recommend_cb import ContentBasedRecommender
from modules.recommend_hybrid import HybridRecommender
from modules.evaluation import Evaluator


def run_data_collection():
    """Step 1: Data Collection"""
    print("\n" + "=" * 60)
    print("STEP 1: DATA COLLECTION")
    print("=" * 60)

    collector = RealTourismDataCollector()

    # Collect attractions from multiple cities
    all_attractions = []
    cities = ["北京", "上海", "杭州", "西安", "成都", "桂林"]

    for city in cities:
        df = collector.collect_attractions_from_ctrip(city, pages=2)
        if not df.empty:
            all_attractions.append(df)

    attractions_df = pd.concat(all_attractions, ignore_index=True)
    attractions_df.to_csv("./data/raw/real_attractions.csv", index=False, encoding='utf-8-sig')
    print(f"✓ Attractions collected: {len(attractions_df)}")

    # Generate users
    users_df = collector.generate_realistic_users(100)
    users_df.to_csv("./data/raw/real_users.csv", index=False, encoding='utf-8-sig')
    print(f"✓ Users generated: {len(users_df)}")

    # Generate ratings
    ratings_df = collector.generate_realistic_ratings(users_df, attractions_df)
    ratings_df.to_csv("./data/raw/real_ratings.csv", index=False, encoding='utf-8-sig')
    print(f"✓ Ratings generated: {len(ratings_df)}")

    # Collect statistics
    stats_df = collector.collect_government_statistics()
    print(f"✓ Statistics collected: {len(stats_df)} cities")

    return attractions_df, users_df, ratings_df


def run_preprocessing():
    """Step 2: Data Preprocessing"""
    print("\n" + "=" * 60)
    print("STEP 2: DATA PREPROCESSING")
    print("=" * 60)

    preprocessor = DataPreprocessor()
    stats = preprocessor.run_pipeline()
    return stats


def run_user_profiles():
    """Step 3: Build User Profiles"""
    print("\n" + "=" * 60)
    print("STEP 3: USER PROFILE BUILDING")
    print("=" * 60)

    builder = UserProfileBuilder()
    profiles, clusters = builder.build_user_profiles()
    return profiles, clusters


def run_recommendation_models():
    """Step 4: Train Recommendation Models"""
    print("\n" + "=" * 60)
    print("STEP 4: RECOMMENDATION MODELS")
    print("=" * 60)

    # Collaborative Filtering
    print("\n[4.1] Collaborative Filtering")
    cf = CollaborativeFiltering()
    cf.calculate_user_similarity()
    cf.calculate_item_similarity()

    # Content-Based
    print("\n[4.2] Content-Based Recommendation")
    cb = ContentBasedRecommender()
    cb.build_item_profiles()

    # Hybrid
    print("\n[4.3] Hybrid Recommendation")
    hybrid = HybridRecommender()

    return cf, cb, hybrid


def run_evaluation():
    """Step 5: Model Evaluation"""
    print("\n" + "=" * 60)
    print("STEP 5: MODEL EVALUATION")
    print("=" * 60)

    evaluator = Evaluator()
    results = evaluator.run_all_evaluations()
    return results


def generate_sample_recommendations(hybrid, users_df):
    """Step 6: Generate Sample Recommendations"""
    print("\n" + "=" * 60)
    print("STEP 6: SAMPLE RECOMMENDATIONS")
    print("=" * 60)

    sample_users = users_df['user_id'].head(5).tolist()

    for user_id in sample_users:
        print(f"\n📋 Recommendations for User: {user_id}")
        print("-" * 50)

        recs = hybrid.recommend_with_explanation(user_id, n=5)

        for i, rec in enumerate(recs, 1):
            print(f"\n  {i}. {rec['name']}")
            print(f"     📍 {rec['city']} | 🏷️ {rec['type_clean']}")
            print(f"     ⭐ Rating: {rec['rating']} | Score: {rec['score']:.3f}")
            print(f"     💡 {rec['explanation']}")


def main():
    """Main execution function"""
    print("=" * 60)
    print("SMART TOURISM RECOMMENDATION SYSTEM")
    print("Advanced Travel Planning with AI")
    print("=" * 60)
    print("\nDeveloped by: [Your Name]")
    print("Course: Smart Tourism System")
    print("=" * 60)

    # Create necessary directories
    os.makedirs("./data/raw", exist_ok=True)
    os.makedirs("./data/processed", exist_ok=True)

    # Run complete pipeline
    try:
        # Step 1: Data Collection
        attractions, users, ratings = run_data_collection()

        # Step 2: Data Preprocessing
        stats = run_preprocessing()

        # Step 3: User Profiles
        profiles, clusters = run_user_profiles()

        # Step 4: Recommendation Models
        cf, cb, hybrid = run_recommendation_models()

        # Step 5: Evaluation
        results = run_evaluation()

        # Step 6: Sample Recommendations
        generate_sample_recommendations(hybrid, users)

        # Final Summary
        print("\n" + "=" * 60)
        print("SYSTEM INITIALIZATION COMPLETE!")
        print("=" * 60)
        print("\n📊 System Statistics:")
        print(f"   • Total Attractions: {stats['total_attractions']}")
        print(f"   • Total Users: {stats['total_users']}")
        print(f"   • Total Ratings: {stats['total_ratings']}")
        print(f"   • Average Rating: {stats['avg_rating']:.2f}")
        print(f"   • User Clusters: {len(clusters)}")

        print("\n🎯 Best Performing Model:")
        best_model = results.loc[results['rmse'].idxmin()]
        print(f"   • Method: {best_model['method']}")
        print(f"   • RMSE: {best_model['rmse']:.4f}")
        print(f"   • MAE: {best_model['mae']:.4f}")

        print("\n💡 To launch the web interface:")
        print("   python code/web/app.py")
        print("   Then visit: http://localhost:5000")

    except Exception as e:
        print(f"\n❌ Error during execution: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()