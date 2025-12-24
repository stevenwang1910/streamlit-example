import numpy as np
import pandas as pd
import random
from datetime import datetime
from scipy import stats

# 配置参数
CONFIG = {
    'num_samples': 5000,
    'cities': {
        '北京': {'mean_price': 65000, 'std_price': 25000, 'population': 21540000},
        '上海': {'mean_price': 62000, 'std_price': 22000, 'population': 24280000},
        '广州': {'mean_price': 38000, 'std_price': 15000, 'population': 15300000},
        '深圳': {'mean_price': 58000, 'std_price': 20000, 'population': 13440000},
        '杭州': {'mean_price': 32000, 'std_price': 12000, 'population': 10360000},
        '南京': {'mean_price': 28000, 'std_price': 10000, 'population': 8500000},
        '成都': {'mean_price': 22000, 'std_price': 8000, 'population': 16580000},
        '武汉': {'mean_price': 18000, 'std_price': 7000, 'population': 11080000}
    },
    'regions': {
        '核心区': {'price_multiplier': 1.4, 'infra_score': 0.9},
        '城区': {'price_multiplier': 1.2, 'infra_score': 0.7},
        '郊区': {'price_multiplier': 0.9, 'infra_score': 0.4},
        '远郊区': {'price_multiplier': 0.7, 'infra_score': 0.2}
    },
    'room_types': ['1室1厅', '2室1厅', '2室2厅', '3室1厅', '3室2厅', '4室2厅', '5室及以上'],
    'orientations': ['东', '南', '西', '北', '东南', '西南', '东北', '西北'],
    'orientation_scores': {'东': 0.8, '南': 1.0, '西': 0.7, '北': 0.6, '东南': 0.9, '西南': 0.85, '东北': 0.8, '西北': 0.75},
    'years_built_range': [1980, 2023],
    'floor_range': [1, 30],
    'area_range': [30, 200],
    'distance_range': [0, 30],
    'facilities_count_range': [0, 10],
    'price_index_range': [80, 120],
    'interest_rate_range': [3.0, 6.0],
    'gdp_growth_range': [0, 8.0]
}

def generate_housing_data():
    """
    生成包含多维度特征的模拟房价数据
    """
    data = []
    
    for _ in range(CONFIG['num_samples']):
        # 选择城市
        city = random.choice(list(CONFIG['cities'].keys()))
        city_config = CONFIG['cities'][city]
        
        # 选择区域
        region = random.choice(list(CONFIG['regions'].keys()))
        region_config = CONFIG['regions'][region]
        
        # 房产基本信息
        area = np.random.uniform(*CONFIG['area_range'])
        room_type = random.choice(CONFIG['room_types'])
        orientation = random.choice(CONFIG['orientations'])
        floor = random.randint(*CONFIG['floor_range'])
        year_built = random.randint(*CONFIG['years_built_range'])
        
        # 地理位置特征
        distance = np.random.uniform(*CONFIG['distance_range'])
        facilities_count = random.randint(*CONFIG['facilities_count_range'])
        
        # 市场环境因素
        price_index = np.random.uniform(*CONFIG['price_index_range'])
        interest_rate = np.random.uniform(*CONFIG['interest_rate_range'])
        gdp_growth = np.random.uniform(*CONFIG['gdp_growth_range'])
        
        # 计算房价（基于多个因素的综合模型）
        base_price = city_config['mean_price'] * region_config['price_multiplier']
        
        # 面积因素（非线性关系）
        area_factor = np.log(area) * 10000
        
        # 户型因素
        room_factor = {'1室1厅': 0.8, '2室1厅': 0.9, '2室2厅': 1.0, '3室1厅': 1.1, '3室2厅': 1.2, '4室2厅': 1.4, '5室及以上': 1.6}[room_type]
        
        # 朝向因素
        orientation_factor = CONFIG['orientation_scores'][orientation]
        
        # 楼层因素（中间楼层价格最高）
        floor_factor = 1 - (abs(floor - 15) / 15) * 0.2
        
        # 建筑年代因素（房龄越小价格越高）
        age_factor = 1 - ((2023 - year_built) / 43) * 0.3
        
        # 距离因素（距离市中心越近价格越高）
        distance_factor = 1 - (distance / 30) * 0.4
        
        # 设施因素（配套设施越多价格越高）
        facilities_factor = 1 + (facilities_count / 10) * 0.2
        
        # 市场因素
        market_factor = (price_index / 100) * (1 - (interest_rate - 4.5) / 10)
        
        # 经济因素
        economic_factor = 1 + (gdp_growth / 8) * 0.15
        
        # 综合计算房价
        price = base_price + area_factor
        price *= room_factor * orientation_factor * floor_factor * age_factor
        price *= distance_factor * facilities_factor * market_factor * economic_factor
        
        # 添加随机噪声
        noise = np.random.normal(0, 0.08)
        price *= (1 + noise)
        
        # 确保价格为正数
        price = max(price, 5000)
        
        # 记录数据
        data.append({
            '城市': city,
            '区域': region,
            '面积': round(area, 2),
            '户型': room_type,
            '朝向': orientation,
            '楼层': floor,
            '建筑年代': year_built,
            '距离市中心距离': round(distance, 2),
            '周边设施数量': facilities_count,
            '当地房价指数': round(price_index, 2),
            '贷款利率': round(interest_rate, 2),
            'GDP增长率': round(gdp_growth, 2),
            '房价': round(price, 2)
        })
    
    return pd.DataFrame(data)

def save_data_to_csv(df, filename='housing_data.csv'):
    """
    将生成的数据保存为CSV文件
    """
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"数据已成功保存到 {filename}")
    print(f"生成了 {len(df)} 条记录")

def generate_and_save_data():
    """
    生成数据并保存
    """
    df = generate_housing_data()
    save_data_to_csv(df)
    return df

if __name__ == '__main__':
    generate_and_save_data()