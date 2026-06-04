"""
协同过滤推荐模块 - 实现基于用户和基于物品的协同过滤
"""

import os
import sys

# 获取项目根目录并切换到该目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(PROJECT_ROOT)

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pickle


class CollaborativeFiltering:
    """协同过滤推荐器"""

    def __init__(self):
        self.data_dir = "./data/processed"
        self.user_similarity = None
        self.item_similarity = None
        self.load_data()

    def load_data(self):
        """加载数据"""
        self.user_item_matrix = pd.read_csv(f"{self.data_dir}/user_item_matrix.csv", index_col=0, encoding='utf-8-sig')
        self.ratings = pd.read_csv(f"{self.data_dir}/ratings_clean.csv", encoding='utf-8-sig')
        self.attractions = pd.read_csv(f"{self.data_dir}/attractions_clean.csv", encoding='utf-8-sig')

        # 确保列名为整数类型
        self.user_item_matrix.columns = self.user_item_matrix.columns.astype(int)

        self.users = self.user_item_matrix.index.tolist()
        self.items = self.user_item_matrix.columns.tolist()

        print(f"协同过滤数据加载完成: {len(self.users)} 个用户, {len(self.items)} 个景点")

    def calculate_user_similarity(self):
        """计算用户-用户相似度矩阵"""
        print("正在计算用户相似度矩阵...")
        # 计算余弦相似度
        self.user_similarity = cosine_similarity(self.user_item_matrix)
        print(f"用户相似度矩阵形状: {self.user_similarity.shape}")
        return self.user_similarity

    def calculate_item_similarity(self):
        """计算物品-物品相似度矩阵"""
        print("正在计算物品相似度矩阵...")
        # 转置矩阵后计算相似度
        item_matrix = self.user_item_matrix.T
        self.item_similarity = cosine_similarity(item_matrix)
        print(f"物品相似度矩阵形状: {self.item_similarity.shape}")
        return self.item_similarity

    def ensure_similarity_matrices(self):
        """确保相似度矩阵已计算"""
        if self.user_similarity is None:
            self.calculate_user_similarity()
        if self.item_similarity is None:
            self.calculate_item_similarity()

    def recommend_user_based(self, user_id, n_recommendations=10):
        """
        基于用户的协同过滤推荐
        找到相似用户，推荐他们喜欢的景点
        """
        self.ensure_similarity_matrices()

        if user_id not in self.users:
            print(f"用户 {user_id} 不存在")
            return []

        user_idx = self.users.index(user_id)

        # 获取该用户的相似度分数
        user_similarities = self.user_similarity[user_idx]

        # 获取用户已经评过分的景点
        user_rated = set(self.user_item_matrix.loc[user_id][self.user_item_matrix.loc[user_id] > 0].index)

        # 找到最相似的K个用户（排除自己）
        k = min(20, len(self.users) - 1)
        similar_users_idx = np.argsort(user_similarities)[::-1][1:k + 1]

        # 计算每个未评分景点的预测评分
        predictions = {}

        for item in self.items:
            if item in user_rated:
                continue

            weighted_sum = 0
            similarity_sum = 0

            for sim_idx in similar_users_idx:
                sim_user = self.users[sim_idx]
                rating = self.user_item_matrix.loc[sim_user, item]

                if rating > 0:
                    similarity = user_similarities[sim_idx]
                    weighted_sum += similarity * rating
                    similarity_sum += similarity

            if similarity_sum > 0:
                predicted_rating = weighted_sum / similarity_sum
                predictions[item] = predicted_rating

        # 排序并取前N个
        recommended_items = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]

        # 获取景点详情
        recommendations = []
        for item_id, score in recommended_items:
            attraction = self.attractions[self.attractions['id'] == item_id]
            if not attraction.empty:
                rec = attraction.iloc[0].to_dict()
                rec['score'] = float(score)
                rec['method'] = '基于用户的协同过滤'
                recommendations.append(rec)

        return recommendations

    def recommend_item_based(self, user_id, n_recommendations=10):
        """
        基于物品的协同过滤推荐
        推荐与用户喜欢的景点相似的景点
        """
        self.ensure_similarity_matrices()

        if user_id not in self.users:
            print(f"用户 {user_id} 不存在")
            return []

        # 获取用户的评分
        user_ratings = self.user_item_matrix.loc[user_id]
        user_liked_items = user_ratings[user_ratings > 0].index.tolist()

        if not user_liked_items:
            # 如果用户没有评分，返回热门推荐
            return self.recommend_popular(n_recommendations)

        # 计算每个未评分物品的预测评分
        item_scores = {}

        for liked_item in user_liked_items:
            liked_idx = self.items.index(liked_item)
            rating = user_ratings[liked_item]

            # 获取该物品与其他物品的相似度
            similarities = self.item_similarity[liked_idx]

            for j, item in enumerate(self.items):
                if item in user_liked_items:
                    continue

                if item not in item_scores:
                    item_scores[item] = 0

                # 加权累加
                item_scores[item] += similarities[j] * rating

        # 排序并取前N个
        recommended_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]

        # 获取景点详情
        recommendations = []
        for item_id, score in recommended_items:
            attraction = self.attractions[self.attractions['id'] == item_id]
            if not attraction.empty:
                rec = attraction.iloc[0].to_dict()
                rec['score'] = float(score)
                rec['method'] = '基于物品的协同过滤'
                recommendations.append(rec)

        return recommendations

    def recommend_hybrid_cf(self, user_id, n_recommendations=10, user_weight=0.5):
        """
        混合协同过滤（用户基+物品基）
        """
        user_based = self.recommend_user_based(user_id, n_recommendations * 2)
        item_based = self.recommend_item_based(user_id, n_recommendations * 2)

        # 合并分数
        combined_scores = {}

        for rec in user_based:
            item_id = rec['id']
            combined_scores[item_id] = combined_scores.get(item_id, 0) + rec['score'] * user_weight

        for rec in item_based:
            item_id = rec['id']
            combined_scores[item_id] = combined_scores.get(item_id, 0) + rec['score'] * (1 - user_weight)

        # 排序并取前N个
        top_items = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]

        recommendations = []
        for item_id, score in top_items:
            attraction = self.attractions[self.attractions['id'] == item_id]
            if not attraction.empty:
                rec = attraction.iloc[0].to_dict()
                rec['score'] = float(score)
                rec['method'] = '协同过滤混合'
                recommendations.append(rec)

        return recommendations

    def recommend_popular(self, n_recommendations=10):
        """热门推荐（用于冷启动）"""
        popular = self.attractions.nlargest(n_recommendations, 'popularity_score')

        recommendations = []
        for _, attraction in popular.iterrows():
            rec = attraction.to_dict()
            rec['score'] = float(rec['popularity_score'])
            rec['method'] = '热门推荐'
            recommendations.append(rec)

        return recommendations


def main():
    """测试协同过滤"""
    cf = CollaborativeFiltering()
    cf.calculate_user_similarity()
    cf.calculate_item_similarity()

    # 测试推荐
    test_user = cf.users[0]
    print(f"\n为用户 {test_user} 生成推荐:")

    recs = cf.recommend_hybrid_cf(test_user, 5)
    for i, rec in enumerate(recs, 1):
        print(f"  {i}. {rec['name']} - {rec['city']} - 得分: {rec['score']:.3f}")


if __name__ == "__main__":
    main()