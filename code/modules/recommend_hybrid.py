"""
混合推荐模块 - 结合协同过滤和基于内容的推荐
Hybrid Recommendation Module - Combines Collaborative Filtering and Content-Based recommendations
"""

import os
import sys

# 获取项目根目录并切换到该目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(PROJECT_ROOT)
print(f"工作目录: {os.getcwd()}")

import pandas as pd
import numpy as np
from modules.recommend_cf import CollaborativeFiltering
from modules.recommend_cb import ContentBasedRecommender


class HybridRecommender:
    """混合推荐器 - 结合协同过滤和基于内容推荐"""

    def __init__(self, cf_weight=0.7, cb_weight=0.3):
        """
        初始化混合推荐器

        参数:
            cf_weight: 协同过滤权重 (默认0.7，根据评估结果最优)
            cb_weight: 内容推荐权重 (默认0.3)
        """
        print("正在初始化混合推荐引擎...")

        # 初始化各个推荐器
        self.cf = CollaborativeFiltering()
        self.cb = ContentBasedRecommender()

        # 构建模型
        print("正在计算用户相似度...")
        self.cf.calculate_user_similarity()

        print("正在计算物品相似度...")
        self.cf.calculate_item_similarity()

        print("正在构建物品画像...")
        self.cb.build_item_profiles()

        # 设置权重（根据评估结果，CF权重0.7效果最好）
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight

        # 加载数据
        self.data_dir = "./data/processed"
        self.attractions = pd.read_csv(f"{self.data_dir}/attractions_clean.csv", encoding='utf-8-sig')
        self.users = pd.read_csv(f"{self.data_dir}/users_clean.csv", encoding='utf-8-sig')
        self.ratings = pd.read_csv(f"{self.data_dir}/ratings_clean.csv", encoding='utf-8-sig')

        print(f"混合推荐引擎初始化完成")
        print(f"  协同过滤权重: {self.cf_weight}")
        print(f"  内容推荐权重: {self.cb_weight}")

    def set_weights(self, cf_weight=0.7, cb_weight=0.3):
        """
        设置混合推荐权重

        参数:
            cf_weight: 协同过滤权重 (0-1之间)
            cb_weight: 内容推荐权重 (0-1之间)
        """
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        print(f"权重已更新: 协同过滤={cf_weight}, 内容推荐={cb_weight}")

    def recommend(self, user_id, n_recommendations=10):
        """
        生成混合推荐结果

        参数:
            user_id: 用户ID
            n_recommendations: 推荐数量

        返回:
            list: 推荐景点列表
        """
        # 获取两种推荐结果（获取更多以便融合）
        cf_recs = self.cf.recommend_hybrid_cf(user_id, n_recommendations * 3)
        cb_recs = self.cb.recommend(user_id, n_recommendations * 3)

        # 合并评分
        combined_scores = {}

        # 添加协同过滤推荐
        for rec in cf_recs:
            item_id = rec['id']
            # 归一化处理
            normalized_score = min(1.0, rec['score'] / 5.0)
            combined_scores[item_id] = combined_scores.get(item_id, 0) + normalized_score * self.cf_weight

        # 添加内容推荐
        for rec in cb_recs:
            item_id = rec['id']
            # 内容推荐的score已经是0-1之间的相似度
            combined_scores[item_id] = combined_scores.get(item_id, 0) + rec['score'] * self.cb_weight

        # 排序并取前N个
        sorted_items = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]

        # 获取完整景点信息
        recommendations = []
        for item_id, score in sorted_items:
            attraction = self.attractions[self.attractions['id'] == item_id]
            if not attraction.empty:
                rec = attraction.iloc[0].to_dict()
                rec['score'] = score
                rec['cf_weight'] = self.cf_weight
                rec['cb_weight'] = self.cb_weight
                rec['method'] = '混合推荐 (协同过滤+内容推荐)'
                recommendations.append(rec)

        return recommendations

    def recommend_with_explanation(self, user_id, n_recommendations=10):
        """
        生成带解释的推荐结果

        参数:
            user_id: 用户ID
            n_recommendations: 推荐数量

        返回:
            list: 带解释的推荐景点列表
        """
        recommendations = self.recommend(user_id, n_recommendations)

        # 获取用户历史数据用于生成解释
        user_ratings = self.ratings[self.ratings['user_id'] == user_id]

        # 获取用户偏好的景点类型
        user_preferred_types = []
        if len(user_ratings) > 0:
            ratings_with_type = user_ratings.merge(
                self.attractions[['id', 'type_clean']],
                left_on='attraction_id',
                right_on='id'
            )
            if len(ratings_with_type) > 0:
                # 按评分加权统计偏好类型
                type_scores = ratings_with_type.groupby('type_clean').apply(
                    lambda x: (x['rating'] * x['rating']).sum() / x['rating'].sum() if x['rating'].sum() > 0 else 0
                )
                user_preferred_types = type_scores.nlargest(2).index.tolist()

        # 获取用户基本信息
        user_info = self.users[self.users['user_id'] == user_id]
        if not user_info.empty:
            user_age = user_info.iloc[0]['age']
            user_budget = user_info.iloc[0]['travel_budget']
            user_preference = user_info.iloc[0]['preference_type']
        else:
            user_age = 30
            user_budget = 3000
            user_preference = "自然风光"

        # 为每个推荐生成解释
        for rec in recommendations:
            explanations = []

            # 1. 基于偏好的解释
            if rec['type_clean'] in user_preferred_types:
                explanations.append(f"符合您偏好的{rec['type_clean']}类型")
            elif rec['type_clean'] == user_preference:
                explanations.append(f"匹配您的偏好设定：{user_preference}")

            # 2. 基于评分的解释
            if rec['rating'] >= 4.8:
                explanations.append(f"超人气景点（{rec['rating']}⭐，用户力荐）")
            elif rec['rating'] >= 4.5:
                explanations.append(f"热门推荐（{rec['rating']}⭐，好评如潮）")
            elif rec['rating'] >= 4.0:
                explanations.append(f"品质之选（{rec['rating']}⭐，值得一去）")

            # 3. 基于价格的解释
            if rec['price_level'] == '免费':
                explanations.append("免费景点，无需门票")
            elif rec['price_level'] == '经济' and user_budget < 3000:
                explanations.append("经济实惠，符合您的预算")
            elif rec['price_level'] == '中等' and 3000 <= user_budget < 6000:
                explanations.append("性价比高，适合您的消费水平")

            # 4. 基于年龄的解释
            if user_age < 30:
                if rec['type_clean'] in ['娱乐休闲', '城市体验', '现代建筑']:
                    explanations.append("深受年轻游客喜爱")
            elif user_age > 50:
                if rec['type_clean'] in ['历史文化', '自然风光', '康养休闲']:
                    explanations.append("适合深度文化体验")

            # 5. 基于协同过滤的解释（相似用户）
            if self.cf_weight >= 0.5:
                explanations.append("与您品味相似的用户也喜欢这里")

            # 6. 基于内容匹配的解释
            if self.cb_weight >= 0.3:
                # 检查景点标签与用户偏好的匹配
                rec_tags = str(rec.get('tags', '')).split(',')
                matched_tags = []
                for tag in rec_tags:
                    if tag in ['历史', '文化', '古迹', '世界遗产'] and user_preference in ['历史文化']:
                        matched_tags.append(tag)
                    elif tag in ['自然', '山水', '湖泊', '森林'] and user_preference in ['自然风光']:
                        matched_tags.append(tag)
                    elif tag in ['亲子', '乐园', '游乐'] and user_preference in ['亲子活动', '娱乐休闲']:
                        matched_tags.append(tag)

                if matched_tags:
                    explanations.append(f"景点特色：{','.join(matched_tags[:2])}")

            # 7. 默认解释
            if not explanations:
                explanations.append("综合评分较高，推荐给您")

            # 合并解释
            rec['explanation'] = '；'.join(explanations)

            # 添加匹配度百分比
            rec['match_percentage'] = min(100, int(rec['score'] * 100))

        return recommendations

    def recommend_for_new_user(self, n_recommendations=10):
        """
        为新用户推荐（无历史行为时使用）
        基于热门景点和用户画像的默认推荐

        参数:
            n_recommendations: 推荐数量

        返回:
            list: 热门景点推荐列表
        """
        # 推荐热门景点
        popular = self.attractions.nlargest(n_recommendations, 'popularity_score')

        recommendations = []
        for _, attraction in popular.iterrows():
            rec = attraction.to_dict()
            rec['score'] = rec['popularity_score']
            rec['method'] = '热门推荐 (新用户)'
            rec['explanation'] = '热门景点，广受好评'
            rec['match_percentage'] = min(100, int(rec['popularity_score'] * 20))
            recommendations.append(rec)

        return recommendations

    def recommend_by_type(self, user_id, attraction_type, n_recommendations=10):
        """
        按类型推荐景点

        参数:
            user_id: 用户ID
            attraction_type: 景点类型
            n_recommendations: 推荐数量

        返回:
            list: 指定类型的推荐列表
        """
        # 获取该类型的景点
        type_attractions = self.attractions[self.attractions['type_clean'] == attraction_type]

        if len(type_attractions) == 0:
            return []

        # 获取用户偏好
        user_ratings = self.ratings[self.ratings['user_id'] == user_id]

        # 如果用户有历史，根据用户偏好排序
        if len(user_ratings) > 0:
            # 获取用户平均评分
            user_avg = user_ratings['rating'].mean()

            # 计算每个景点的推荐分数
            for idx, row in type_attractions.iterrows():
                # 基础分：景点评分
                base_score = row['rating'] / 5.0
                # 热度分
                popularity_score = row['popularity_score'] / 5.0
                # 综合分
                combined_score = base_score * 0.6 + popularity_score * 0.4
                type_attractions.at[idx, 'recommend_score'] = combined_score

            # 按推荐分数排序
            type_attractions = type_attractions.sort_values('recommend_score', ascending=False)
        else:
            # 新用户，按热度排序
            type_attractions = type_attractions.sort_values('popularity_score', ascending=False)

        # 获取推荐
        recommendations = []
        for _, attraction in type_attractions.head(n_recommendations).iterrows():
            rec = attraction.to_dict()
            rec['score'] = rec.get('recommend_score', rec['popularity_score'])
            rec['method'] = f'按类型推荐 ({attraction_type})'
            rec['explanation'] = f'为您推荐{attraction_type}类景点'
            rec['match_percentage'] = min(100, int(rec['score'] * 100))
            recommendations.append(rec)

        return recommendations

    def get_recommendation_summary(self, user_id):
        """
        获取用户推荐摘要信息

        参数:
            user_id: 用户ID

        返回:
            dict: 推荐摘要
        """
        summary = {
            'user_id': user_id,
            'total_recommendations': 0,
            'top_categories': [],
            'avg_match_score': 0,
            'recommendations': []
        }

        # 获取推荐
        recommendations = self.recommend_with_explanation(user_id, 10)

        if recommendations:
            summary['total_recommendations'] = len(recommendations)
            summary['avg_match_score'] = sum(r['match_percentage'] for r in recommendations) / len(recommendations)

            # 统计推荐类型分布
            type_counts = {}
            for rec in recommendations:
                t = rec['type_clean']
                type_counts[t] = type_counts.get(t, 0) + 1

            # 获取Top类型
            summary['top_categories'] = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)[:3]
            summary['recommendations'] = recommendations

        return summary


def main():
    """测试混合推荐器"""
    print("=" * 60)
    print("混合推荐器测试")
    print("=" * 60)

    # 初始化推荐器
    hybrid = HybridRecommender(cf_weight=0.7, cb_weight=0.3)

    # 获取测试用户
    test_users = hybrid.users['user_id'].head(3).tolist()

    for user_id in test_users:
        print(f"\n{'=' * 50}")
        print(f"用户: {user_id}")
        print(f"{'=' * 50}")

        # 获取用户信息
        user_info = hybrid.users[hybrid.users['user_id'] == user_id]
        if not user_info.empty:
            print(f"年龄: {user_info.iloc[0]['age']}岁")
            print(f"偏好: {user_info.iloc[0]['preference_type']}")
            print(f"预算: {user_info.iloc[0]['travel_budget']}元")

        # 获取推荐
        recommendations = hybrid.recommend_with_explanation(user_id, 5)

        print(f"\n推荐景点 ({len(recommendations)}个):")
        for i, rec in enumerate(recommendations, 1):
            print(f"\n  {i}. {rec['name']}")
            print(f"     城市: {rec['city']} | 类型: {rec['type_clean']}")
            print(f"     评分: {rec['rating']}⭐ | 匹配度: {rec['match_percentage']}%")
            print(f"     推荐理由: {rec['explanation']}")

    # 测试摘要功能
    print(f"\n{'=' * 60}")
    print("推荐摘要测试")
    print(f"{'=' * 60}")

    summary = hybrid.get_recommendation_summary(test_users[0])
    print(f"用户: {summary['user_id']}")
    print(f"推荐数量: {summary['total_recommendations']}")
    print(f"平均匹配度: {summary['avg_match_score']:.1f}%")
    print(f"推荐类型分布: {summary['top_categories']}")


if __name__ == "__main__":
    main()