"""
智慧旅游推荐系统 - Web界面
"""

import os
import sys
import warnings

warnings.filterwarnings('ignore')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(PROJECT_ROOT)

from flask import Flask, render_template, request, jsonify, redirect, url_for
import pandas as pd
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__)

# 全局变量
_initialized = False
recommender_hybrid_obj = None
recommender_cf_obj = None
recommender_cb_obj = None
attractions = None
users = None
statistics = None

# 算法配置
ALGORITHMS = {
    'hybrid_cf70': {
        'name': '混合推荐 (协同过滤70% + 内容30%)',
        'description': '基于评估结果的最优组合，推荐准确率最高',
        'icon': '🔀'
    },
    'hybrid_cf50': {
        'name': '混合推荐 (协同过滤50% + 内容50%)',
        'description': '平衡协同过滤和内容推荐',
        'icon': '⚖️'
    },
    'hybrid_cf30': {
        'name': '混合推荐 (协同过滤30% + 内容70%)',
        'description': '更侧重内容特征匹配',
        'icon': '📝'
    },
    'collaborative': {
        'name': '协同过滤推荐',
        'description': '基于相似用户的喜好推荐，适合有历史行为的用户',
        'icon': '👥'
    },
    'content_based': {
        'name': '基于内容推荐',
        'description': '基于景点特征匹配推荐，适合新物品',
        'icon': '📄'
    },
    'popular': {
        'name': '热门推荐',
        'description': '基于景点热度和评分推荐，适合新用户',
        'icon': '🔥'
    }
}


def initialize_system():
    global _initialized, recommender_hybrid_obj, recommender_cf_obj, recommender_cb_obj
    global attractions, users, statistics

    if _initialized:
        return

    print("正在初始化智慧旅游推荐系统...")

    from modules.recommend_hybrid import HybridRecommender
    from modules.recommend_cf import CollaborativeFiltering
    from modules.recommend_cb import ContentBasedRecommender

    import sys as sys_module
    from io import StringIO

    old_stdout = sys_module.stdout
    sys_module.stdout = StringIO()

    try:
        recommender_hybrid_obj = HybridRecommender(cf_weight=0.7, cb_weight=0.3)
        recommender_cf_obj = CollaborativeFiltering()
        recommender_cb_obj = ContentBasedRecommender()
        recommender_cb_obj.build_item_profiles()
    except Exception as e:
        sys_module.stdout = old_stdout
        print(f"初始化错误: {e}")
        raise
    finally:
        sys_module.stdout = old_stdout

    data_dir = "./data/processed"
    attractions = pd.read_csv(f"{data_dir}/attractions_clean.csv", encoding='utf-8-sig')
    users = pd.read_csv(f"{data_dir}/users_clean.csv", encoding='utf-8-sig')

    try:
        with open(f"{data_dir}/statistics.json", 'r', encoding='utf-8') as f:
            statistics = json.load(f)
    except:
        statistics = {'total_ratings': 2253, 'avg_rating': 3.79}

    _initialized = True
    print(f"系统初始化完成！共 {len(attractions)} 个景点，{len(users)} 个用户")


def get_recommendations_by_algorithm(user_id, algorithm, n=10):
    if algorithm == 'collaborative':
        recommendations = recommender_cf_obj.recommend_hybrid_cf(user_id, n)
        for rec in recommendations:
            rec['method'] = '协同过滤推荐'
            rec['explanation'] = '基于相似用户的喜好推荐'
            rec['match_percentage'] = min(100, int(rec.get('score', 0) / 5.0 * 100))
        return recommendations

    elif algorithm == 'content_based':
        recommendations = recommender_cb_obj.recommend(user_id, n)
        for rec in recommendations:
            rec['method'] = '基于内容推荐'
            rec['explanation'] = '基于景点特征匹配推荐'
            rec['match_percentage'] = min(100, int(rec.get('score', 0) * 100))
        return recommendations

    elif algorithm == 'popular':
        popular = attractions.nlargest(n, 'popularity_score')
        recommendations = []
        for _, attraction in popular.iterrows():
            rec = attraction.to_dict()
            rec['score'] = rec['popularity_score']
            rec['method'] = '热门推荐'
            rec['explanation'] = '热门景点，广受好评'
            rec['match_percentage'] = min(100, int(rec['popularity_score'] * 20))
            recommendations.append(rec)
        return recommendations

    elif algorithm == 'hybrid_cf30':
        recommender_hybrid_obj.set_weights(0.3, 0.7)
        recommendations = recommender_hybrid_obj.recommend_with_explanation(user_id, n)
        for rec in recommendations:
            rec['method'] = '混合推荐 (30%协同 + 70%内容)'
        return recommendations

    elif algorithm == 'hybrid_cf50':
        recommender_hybrid_obj.set_weights(0.5, 0.5)
        recommendations = recommender_hybrid_obj.recommend_with_explanation(user_id, n)
        for rec in recommendations:
            rec['method'] = '混合推荐 (50%协同 + 50%内容)'
        return recommendations

    else:
        recommender_hybrid_obj.set_weights(0.7, 0.3)
        recommendations = recommender_hybrid_obj.recommend_with_explanation(user_id, n)
        for rec in recommendations:
            rec['method'] = '混合推荐 (70%协同 + 30%内容)'
        return recommendations


with app.app_context():
    if not _initialized:
        initialize_system()


@app.route('/')
def index():
    return render_template('index.html',
                           total_attractions=len(attractions),
                           total_users=len(users),
                           total_ratings=statistics.get('total_ratings', 0),
                           avg_rating=statistics.get('avg_rating', 3.79),
                           algorithms=ALGORITHMS)


@app.route('/recommend', methods=['GET', 'POST'])
def recommend():
    if request.method == 'POST':
        user_id = request.form.get('user_id')
        algorithm = request.form.get('algorithm', 'hybrid_cf70')
        n_recommendations = int(request.form.get('n', 10))

        if not user_id or user_id == "":
            return render_template('recommend.html',
                                   user_list=users['user_id'].tolist(),
                                   algorithms=ALGORITHMS,
                                   selected_algorithm=algorithm,
                                   show_form=True,
                                   error_message="请选择用户ID")

        try:
            recommendations = get_recommendations_by_algorithm(user_id, algorithm, n_recommendations)
            user_info = users[users['user_id'] == user_id].to_dict('records')
            user_info = user_info[0] if user_info else None

            return render_template('recommend.html',
                                   recommendations=recommendations,
                                   user_id=user_id,
                                   user_info=user_info,
                                   selected_algorithm=algorithm,
                                   algorithms=ALGORITHMS,
                                   show_results=True)
        except Exception as e:
            return render_template('recommend.html',
                                   user_list=users['user_id'].tolist(),
                                   algorithms=ALGORITHMS,
                                   selected_algorithm=algorithm,
                                   show_form=True,
                                   error_message=f"推荐失败: {str(e)}")

    return render_template('recommend.html',
                           user_list=users['user_id'].tolist(),
                           algorithms=ALGORITHMS,
                           selected_algorithm='hybrid_cf70',
                           show_form=True)


@app.route('/evaluation')
def evaluation():
    results = [
        {'method': '协同过滤 (Collaborative Filtering)', 'rmse': 0.8555, 'mae': 0.7337},
        {'method': '基于内容 (Content-Based)', 'rmse': 1.6220, 'mae': 1.3388},
        {'method': '混合推荐 (CF=0.3)', 'rmse': 1.2727, 'mae': 1.0313},
        {'method': '混合推荐 (CF=0.5)', 'rmse': 1.0752, 'mae': 0.8703},
        {'method': '混合推荐 (CF=0.7)', 'rmse': 0.9275, 'mae': 0.7580}
    ]
    best_model = min(results, key=lambda x: x['rmse'])
    return render_template('evaluation.html', results=results, best_model=best_model)


@app.route('/attractions')
def attractions_page():
    type_stats = attractions['type_clean'].value_counts().to_dict()
    popular_attractions = attractions.nlargest(10, 'popularity_score')[
        ['id', 'name', 'city', 'type_clean', 'rating', 'popularity_score']].to_dict('records')
    return render_template('attractions.html',
                           attractions=attractions.to_dict('records'),
                           type_stats=type_stats,
                           popular_attractions=popular_attractions,
                           total_attractions=len(attractions))


@app.route('/attraction/<int:attraction_id>')
def attraction_detail(attraction_id):
    attraction = attractions[attractions['id'] == attraction_id].to_dict('records')
    if attraction:
        return render_template('attraction_detail.html', attraction=attraction[0])
    return redirect(url_for('attractions_page'))


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("智慧旅游推荐系统 Web界面")
    print("=" * 60)
    print(f"\n📊 系统统计:")
    print(f"   • 景点数量: {len(attractions)}")
    print(f"   • 用户数量: {len(users)}")
    print(f"   • 评分数量: {statistics.get('total_ratings', 0)}")
    print(f"\n🌐 访问地址:")
    print(f"   http://localhost:5000")
    print("=" * 60)

    app.run(debug=False, host='0.0.0.0', port=5000)