import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class HousePricePredictor:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.feature_names = None
        self.target_name = '总价(万元)'
        self.cities = ['北京', '上海', '广州', '深圳', '杭州', '南京', '成都', '武汉', '西安', '重庆']
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """加载房价数据"""
        df = pd.read_csv(file_path, encoding='utf-8-sig')
        return df
    
    def preprocess_data(self, df: pd.DataFrame) -> tuple:
        """数据预处理"""
        # 处理缺失值
        df = df.dropna()
        
        # 选择特征和目标变量
        features = [
            '城市', '区域', '面积', '户型', '朝向', '建筑年代', '距离市中心(km)',
            '绿化率', '容积率', '物业费', '小区规模', '楼层', '装修情况', '电梯',
            '车位比例', '学区', '地铁距离', '公交站点距离', '医院距离', '商场距离',
            '公园距离', '银行距离', '超市距离', '餐厅距离', '健身房距离',
            '房价指数', '贷款利率', 'GDP增长率', '人口增长率', '失业率'
        ]
        
        target = self.target_name
        
        X = df[features]
        y = df[target]
        
        # 特征工程
        numeric_features = [
            '面积', '建筑年代', '距离市中心(km)', '绿化率', '容积率', '物业费', '小区规模',
            '楼层', '车位比例', '地铁距离', '公交站点距离', '医院距离', '商场距离',
            '公园距离', '银行距离', '超市距离', '餐厅距离', '健身房距离',
            '房价指数', '贷款利率', 'GDP增长率', '人口增长率', '失业率'
        ]
        
        categorical_features = [
            '城市', '区域', '户型', '朝向', '装修情况', '电梯', '学区'
        ]
        
        # 数据预处理管道
        numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        # 转换特征
        X_processed = self.preprocessor.fit_transform(X)
        
        # 获取特征名称
        self.feature_names = (
            numeric_features + 
            list(self.preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_features))
        )
        
        return X_processed, y
    
    def train_model(self, X: pd.DataFrame, y: pd.Series) -> None:
        """训练房价预测模型"""
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 创建随机森林回归模型
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        # 训练模型
        self.model.fit(X_train, y_train)
        
        # 评估模型
        y_pred = self.model.predict(X_test)
        
        print("模型评估结果:")
        print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
        print(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")
        print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
        print(f"R²: {r2_score(y_test, y_pred):.2f}")
        
        return X_test, y_test, y_pred
    
    def save_model(self, model_path: str = 'house_price_model.pkl') -> None:
        """保存模型到文件"""
        joblib.dump({"model": self.model, "preprocessor": self.preprocessor, "feature_names": self.feature_names}, model_path)
        print(f"模型已保存到文件: {model_path}")
    
    def load_model(self, model_path: str = 'house_price_model.pkl') -> None:
        """从文件加载模型"""
        model_data = joblib.load(model_path)
        self.model = model_data["model"]
        self.preprocessor = model_data["preprocessor"]
        self.feature_names = model_data["feature_names"]
        print(f"模型已从文件加载: {model_path}")
    
    def predict_price(self, features: dict) -> float:
        """预测房价"""
        if not self.model or not self.preprocessor:
            raise ValueError("模型未训练或未加载")
        
        # 将特征转换为DataFrame
        df = pd.DataFrame([features])
        
        # 预处理特征
        features_processed = self.preprocessor.transform(df)
        
        # 预测房价
        price = self.model.predict(features_processed)
        
        return price[0]
    
    def get_feature_importance(self) -> pd.DataFrame:
        """获取特征重要性"""
        if not self.model or not self.feature_names:
            raise ValueError("模型未训练或特征名称未设置")
        
        importances = self.model.feature_importances_
        feature_importance = pd.DataFrame({
            '特征': self.feature_names,
            '重要性': importances
        }).sort_values(by='重要性', ascending=False)
        
        return feature_importance
    
    def analyze_data(self, df: pd.DataFrame) -> dict:
        """数据分析"""
        analysis = {}
        
        # 基本统计信息
        analysis['基本统计'] = df.describe().to_dict()
        
        # 城市房价分布
        city_price = df.groupby('城市')['总价(万元)'].agg(['mean', 'min', 'max', 'count']).round(2).to_dict()
        analysis['城市房价分布'] = city_price
        
        # 面积与房价的相关性
        area_correlation = df['面积'].corr(df['总价(万元)'])
        analysis['面积与房价相关性'] = area_correlation
        
        # 建筑年代与房价的相关性
        age_correlation = df['建筑年代'].corr(df['总价(万元)'])
        analysis['建筑年代与房价相关性'] = age_correlation
        
        # 距离市中心与房价的相关性
        distance_correlation = df['距离市中心(km)'].corr(df['总价(万元)'])
        analysis['距离市中心与房价相关性'] = distance_correlation
        
        return analysis

if __name__ == "__main__":
    predictor = HousePricePredictor()
    
    # 加载数据
    df = predictor.load_data('house_price_data.csv')
    
    # 数据预处理
    X, y = predictor.preprocess_data(df)
    
    # 训练模型
    X_test, y_test, y_pred = predictor.train_model(X, y)
    
    # 保存模型
    predictor.save_model('house_price_model.pkl')
    
    # 获取特征重要性
    feature_importance = predictor.get_feature_importance()
    print("\n特征重要性排名:")
    print(feature_importance.head(20))
    
    # 数据分析
    analysis = predictor.analyze_data(df)
    print("\n数据分析完成！")