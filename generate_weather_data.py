import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# 生成日期范围（2010-2023年）
start_date = datetime(2010, 1, 1)
end_date = datetime(2023, 12, 31)
dates = pd.date_range(start=start_date, end=end_date, freq='M')

# 国家和地区列表
countries = ['中国', '美国', '印度', '巴西', '俄罗斯', '德国', '法国', '日本', '澳大利亚', '加拿大']
regions = ['北美', '欧洲', '亚洲', '南美洲', '非洲', '大洋洲']

# 生成气温数据
def generate_temperature(year, month, region):
    # 基础气温
    base_temp = {
        '北美': 10,
        '欧洲': 8,
        '亚洲': 15,
        '南美洲': 20,
        '非洲': 25,
        '大洋洲': 22
    }[region]
    
    # 季节波动
    seasonality = 10 * np.sin(2 * np.pi * (month - 1) / 12)
    
    # 逐年上升趋势（全球变暖）
    trend = 0.02 * (year - 2010)
    
    # 随机波动
    random_noise = np.random.normal(0, 2)
    
    return base_temp + seasonality + trend + random_noise

# 生成降水数据
def generate_precipitation(year, month, region):
    # 基础降水量
    base_precip = {
        '北美': 100,
        '欧洲': 80,
        '亚洲': 120,
        '南美洲': 150,
        '非洲': 50,
        '大洋洲': 90
    }[region]
    
    # 季节波动
    seasonality = 50 * np.sin(2 * np.pi * (month - 3) / 12)
    
    # 随机波动
    random_noise = np.random.normal(0, 20)
    
    # 确保降水量非负
    return max(0, base_precip + seasonality + random_noise)

# 生成碳排放数据
def generate_emissions(year, country):
    # 基础碳排放量（亿吨）
    base_emissions = {
        '中国': 10000,
        '美国': 5000,
        '印度': 3000,
        '巴西': 1500,
        '俄罗斯': 1200,
        '德国': 800,
        '法国': 500,
        '日本': 600,
        '澳大利亚': 400,
        '加拿大': 500
    }[country]
    
    # 逐年趋势（增长或减少）
    trend_factor = {
        '中国': 0.05,
        '美国': -0.01,
        '印度': 0.03,
        '巴西': 0.02,
        '俄罗斯': 0.01,
        '德国': -0.02,
        '法国': -0.01,
        '日本': -0.01,
        '澳大利亚': 0.01,
        '加拿大': 0.005
    }[country]
    
    trend = base_emissions * trend_factor * (year - 2010)
    
    # 随机波动
    random_noise = np.random.normal(0, base_emissions * 0.05)
    
    return base_emissions + trend + random_noise

# 创建数据集
data = []
for country in countries:
    # 确定国家所属地区
    if country in ['美国', '加拿大']:
        region = '北美'
    elif country in ['德国', '法国']:
        region = '欧洲'
    elif country in ['中国', '印度', '日本']:
        region = '亚洲'
    elif country == '巴西':
        region = '南美洲'
    elif country == '澳大利亚':
        region = '大洋洲'
    elif country == '俄罗斯':
        region = '欧洲'  # 俄罗斯大部分在欧洲
    else:
        region = '亚洲'
    
    for date in dates:
        year = date.year
        month = date.month
        
        # 生成数据
        temperature = generate_temperature(year, month, region)
        precipitation = generate_precipitation(year, month, region)
        emissions = generate_emissions(year, country)
        
        # 计算异常值
        avg_temp = 15 + 10 * np.sin(2 * np.pi * (month - 1) / 12)
        anomaly = temperature - avg_temp
        
        # 添加到数据列表
        data.append({
            '日期': date,
            '国家': country,
            '地区': region,
            '年份': year,
            '月份': month,
            '气温(℃)': round(temperature, 2),
            '降水(mm)': round(precipitation, 2),
            '碳排放(万吨)': round(emissions, 2),
            '气温异常(℃)': round(anomaly, 2)
        })

# 转换为DataFrame
weather_df = pd.DataFrame(data)

# 保存数据到CSV文件
weather_df.to_csv('weather_data.csv', index=False, encoding='utf-8-sig')

print('气象数据生成完成，已保存为weather_data.csv')