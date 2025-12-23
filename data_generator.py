import numpy as np
import pandas as pd
import random
from datetime import datetime
from typing import List, Dict

class HousePriceDataGenerator:
    def __init__(self):
        # 基础参数设置
        self.cities = ['北京', '上海', '广州', '深圳', '杭州', '南京', '成都', '武汉', '西安', '重庆']
        self.districts = {
            '北京': ['朝阳区', '海淀区', '西城区', '东城区', '丰台区', '石景山区', '通州区', '顺义区'],
            '上海': ['浦东新区', '黄浦区', '静安区', '徐汇区', '长宁区', '普陀区', '虹口区', '杨浦区'],
            '广州': ['天河区', '海珠区', '越秀区', '荔湾区', '白云区', '黄埔区', '番禺区', '花都区'],
            '深圳': ['南山区', '福田区', '罗湖区', '宝安区', '龙岗区', '龙华区', '坪山区', '光明区'],
            '杭州': ['西湖区', '拱墅区', '上城区', '下城区', '滨江区', '余杭区', '萧山区', '富阳区'],
            '南京': ['玄武区', '秦淮区', '建邺区', '鼓楼区', '浦口区', '栖霞区', '雨花台区', '江宁区'],
            '成都': ['锦江区', '青羊区', '金牛区', '武侯区', '成华区', '高新区', '天府新区', '龙泉驿区'],
            '武汉': ['武昌区', '汉口区', '汉阳区', '青山区', '洪山区', '东湖高新区', '东西湖区', '蔡甸区'],
            '西安': ['雁塔区', '碑林区', '莲湖区', '未央区', '长安区', '高新区', '曲江新区', '经开区'],
            '重庆': ['渝中区', '江北区', '南岸区', '九龙坡区', '沙坪坝区', '大渡口区', '巴南区', '北碚区']
        }
        
        self.house_types = ['一居室', '两居室', '三居室', '四居室', '五居室及以上']
        self.orientations = ['朝南', '朝北', '朝东', '朝西', '东南', '西南', '东北', '西北']
        self.floor_ranges = {
            '低层': (1, 6),
            '中层': (7, 12),
            '高层': (13, 30),
            '超高层': (31, 50)
        }
        
        self.facilities = ['学校', '医院', '商场', '公园', '地铁站', '公交站', '银行', '超市', '餐厅', '健身房']
        
    def generate_city_data(self, city: str, num_samples: int) -> pd.DataFrame:
        """生成单个城市的房价数据"""
        data = {
            '城市': [city] * num_samples,
            '区域': [random.choice(self.districts[city]) for _ in range(num_samples)],
            '面积': np.random.normal(loc=100, scale=30, size=num_samples).clip(40, 250).round(1),
            '户型': np.random.choice(self.house_types, size=num_samples, p=[0.1, 0.3, 0.4, 0.15, 0.05]),
            '朝向': np.random.choice(self.orientations, size=num_samples, p=[0.3, 0.1, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05]),
            '建筑年代': np.random.randint(1980, 2024, size=num_samples),
            '距离市中心(km)': np.random.uniform(1, 50, size=num_samples).round(1),
            '绿化率': np.random.uniform(20, 50, size=num_samples).round(1),
            '容积率': np.random.uniform(1.0, 5.0, size=num_samples).round(1),
            '物业费': np.random.uniform(1.0, 10.0, size=num_samples).round(1),
            '小区规模': np.random.randint(100, 2000, size=num_samples),
            '楼层': np.random.randint(1, 50, size=num_samples),
            '装修情况': np.random.choice(['毛坯', '简装', '精装', '豪华装修'], size=num_samples, p=[0.1, 0.4, 0.4, 0.1]),
            '电梯': np.random.choice(['有', '无'], size=num_samples, p=[0.8, 0.2]),
            '车位比例': np.random.uniform(0.5, 2.0, size=num_samples).round(1),
            '学区': np.random.choice(['重点学区', '一般学区', '非学区'], size=num_samples, p=[0.2, 0.6, 0.2]),
            '地铁距离': np.random.uniform(0, 3, size=num_samples).round(1),
            '公交站点距离': np.random.uniform(0, 1, size=num_samples).round(1),
            '医院距离': np.random.uniform(0, 5, size=num_samples).round(1),
            '商场距离': np.random.uniform(0, 2, size=num_samples).round(1),
            '公园距离': np.random.uniform(0, 3, size=num_samples).round(1),
            '银行距离': np.random.uniform(0, 1, size=num_samples).round(1),
            '超市距离': np.random.uniform(0, 1, size=num_samples).round(1),
            '餐厅距离': np.random.uniform(0, 0.5, size=num_samples).round(1),
            '健身房距离': np.random.uniform(0, 2, size=num_samples).round(1),
            '房价指数': np.random.uniform(80, 200, size=num_samples).round(1),
            '贷款利率': np.random.uniform(3.0, 6.0, size=num_samples).round(1),
            'GDP增长率': np.random.uniform(2.0, 8.0, size=num_samples).round(1),
            '人口增长率': np.random.uniform(-1.0, 5.0, size=num_samples).round(1),
            '失业率': np.random.uniform(3.0, 10.0, size=num_samples).round(1)
        }
        
        df = pd.DataFrame(data)
        
        # 计算房价，基于多因素模型
        base_price = self.get_city_base_price(city)
        
        # 面积因素
        area_factor = df['面积'] / 100
        
        # 位置因素
        location_factor = 1 / (df['距离市中心(km)'] / 10 + 1) * 2
        
        # 朝向因素
        orientation_factor = df['朝向'].map({
            '朝南': 1.2, '朝北': 0.8, '朝东': 1.0, '朝西': 0.9,
            '东南': 1.15, '西南': 1.1, '东北': 0.95, '西北': 0.9
        })
        
        # 建筑年代因素
        age_factor = 1 / ((2024 - df['建筑年代']) / 10 + 1)
        
        # 学区因素
        school_factor = df['学区'].map({'重点学区': 1.3, '一般学区': 1.0, '非学区': 0.8})
        
        # 地铁距离因素
        subway_factor = 1 / (df['地铁距离'] + 1) * 1.5
        
        # 商场距离因素
        mall_factor = 1 / (df['商场距离'] + 1) * 1.2
        
        # 楼层因素
        floor_factor = df['楼层'].apply(lambda x: min(1.2, max(0.8, x/20)))
        
        # 装修情况因素
        decoration_factor = df['装修情况'].map({'毛坯': 0.8, '简装': 1.0, '精装': 1.2, '豪华装修': 1.4})
        
        # 综合因素
        total_factor = area_factor * location_factor * orientation_factor * age_factor * school_factor * subway_factor * mall_factor * floor_factor * decoration_factor
        
        # 基础房价 + 随机波动
        df['单价(元/㎡)'] = (base_price * total_factor * np.random.normal(1, 0.1, size=num_samples)).round(0)
        
        # 总价
        df['总价(万元)'] = (df['面积'] * df['单价(元/㎡)'] / 10000).round(1)
        
        return df
    
    def get_city_base_price(self, city: str) -> float:
        """获取不同城市的基础房价"""
        base_prices = {
            '北京': 85000,
            '上海': 80000,
            '广州': 55000,
            '深圳': 75000,
            '杭州': 45000,
            '南京': 40000,
            '成都': 35000,
            '武汉': 30000,
            '西安': 28000,
            '重庆': 25000
        }
        return base_prices.get(city, 30000)
    
    def generate_data(self, total_samples: int = 10000) -> pd.DataFrame:
        """生成完整的房价数据集"""
        city_counts = {city: total_samples // 10 for city in self.cities}
        
        dfs = []
        for city, count in city_counts.items():
            city_df = self.generate_city_data(city, count)
            dfs.append(city_df)
        
        full_df = pd.concat(dfs, ignore_index=True)
        
        # 添加一些噪声和异常值
        self.add_noise(full_df)
        
        return full_df
    
    def add_noise(self, df: pd.DataFrame) -> None:
        """添加噪声和异常值"""
        # 随机添加一些异常值
        outlier_indices = np.random.choice(df.index, size=int(len(df) * 0.01), replace=False)
        df.loc[outlier_indices, '单价(元/㎡)'] *= np.random.uniform(0.5, 2.0, size=len(outlier_indices))
        
        # 添加一些缺失值
        missing_indices = np.random.choice(df.index, size=int(len(df) * 0.02), replace=False)
        df.loc[missing_indices, '地铁距离'] = np.nan
        
        # 随机打乱顺序
        df = df.sample(frac=1).reset_index(drop=True)
    
    def save_data(self, df: pd.DataFrame, filename: str = 'house_price_data.csv') -> None:
        """保存数据到CSV文件"""
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"数据已保存到文件: {filename}")

if __name__ == "__main__":
    generator = HousePriceDataGenerator()
    data = generator.generate_data(total_samples=10000)
    generator.save_data(data, 'house_price_data.csv')
    print(f"生成了 {len(data)} 条记录的房价数据")
    print("数据生成完成！")