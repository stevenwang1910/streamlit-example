import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# 导入数据生成模块
from data_generator import generate_housing_data, save_data_to_csv

# 设置页面配置
st.set_page_config(
    page_title="房价预测工具",
    page_icon="🏠",
    layout="wide"
)

# 自定义样式
st.markdown("""
<style>
    .main { background-color: #f5f5f5; }
    .stButton>button { background-color: #4CAF50; color: white; }
    .stSelectbox>div>div { background-color: white; }
    .metric-card { background-color: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
</style>
""", unsafe_allow_html=True)

# 检查数据文件是否存在，如果不存在则生成
if not os.path.exists('housing_data.csv'):
    st.info("数据文件不存在，正在生成模拟数据...")
    df = generate_housing_data()
    save_data_to_csv(df)
    st.success("数据生成完成！")

# 加载数据
df = pd.read_csv('housing_data.csv')

# 页面标题
st.title("🏠 房价预测工具")
st.markdown("---")

# 侧边栏
st.sidebar.header("控制面板")

# 数据展示选项
show_data = st.sidebar.checkbox("显示原始数据", value=True)
show_analysis = st.sidebar.checkbox("显示数据分析", value=True)
show_prediction = st.sidebar.checkbox("显示预测功能", value=True)

# 主要内容区域
if show_data:
    st.header("📊 数据展示")
    
    # 数据概览
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总记录数", len(df))
    with col2:
        st.metric("平均房价(元/㎡)", f"{df['房价'].mean():,.0f}")
    with col3:
        st.metric("房价标准差", f"{df['房价'].std():,.0f}")
    
    # 数据预览
    st.subheader("数据预览")
    st.dataframe(df.head(10), use_container_width=True)
    
    # 下载数据
    csv = df.to_csv(index=False, encoding='utf-8-sig')
    st.download_button(
        label="下载完整数据",
        data=csv,
        file_name='housing_data.csv',
        mime='text/csv'
    )

if show_analysis:
    st.header("📈 数据分析")
    
    # 房价分布
    st.subheader("房价分布")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df['房价'], kde=True, ax=ax, color='#4CAF50')
    ax.set_xlabel('房价(元/㎡)')
    ax.set_ylabel('数量')
    ax.set_title('房价分布直方图')
    st.pyplot(fig)
    
    # 城市房价对比
    st.subheader("城市房价对比")
    city_price = df.groupby('城市')['房价'].agg(['mean', 'std']).sort_values('mean', ascending=False)
    fig, ax = plt.subplots(figsize=(12, 6))
    city_price['mean'].plot(kind='bar', yerr=city_price['std'], ax=ax, color='#4CAF50', capsize=5)
    ax.set_xlabel('城市')
    ax.set_ylabel('平均房价(元/㎡)')
    ax.set_title('各城市平均房价对比')
    plt.xticks(rotation=45)
    st.pyplot(fig)
    
    # 面积与房价关系
    st.subheader("面积与房价关系")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x='面积', y='房价', data=df, ax=ax, alpha=0.6, color='#4CAF50')
    ax.set_xlabel('面积(㎡)')
    ax.set_ylabel('房价(元/㎡)')
    ax.set_title('面积与房价的关系')
    st.pyplot(fig)
    
    # 特征相关性分析
    st.subheader("特征相关性分析")
    # 计算相关性矩阵
    numeric_cols = ['面积', '楼层', '建筑年代', '距离市中心距离', '周边设施数量', '当地房价指数', '贷款利率', 'GDP增长率', '房价']
    corr = df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
    ax.set_title('特征相关性矩阵')
    st.pyplot(fig)

if show_prediction:
    st.header("🔮 房价预测")
    
    # 准备数据用于模型训练
    # 特征工程
    X = pd.get_dummies(df.drop('房价', axis=1), columns=['城市', '区域', '户型', '朝向'])
    y = df['房价']
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 训练模型
    @st.cache_resource
    def train_models():
        # 线性回归
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        
        # 随机森林
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        
        return lr_model, rf_model
    
    lr_model, rf_model = train_models()
    
    # 模型评估
    y_pred_lr = lr_model.predict(X_test)
    y_pred_rf = rf_model.predict(X_test)
    
    lr_mse = mean_squared_error(y_test, y_pred_lr)
    lr_r2 = r2_score(y_test, y_pred_rf)
    rf_mse = mean_squared_error(y_test, y_pred_rf)
    rf_r2 = r2_score(y_test, y_pred_rf)
    
    # 显示模型评估结果
    st.subheader("模型评估结果")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("线性回归 - MSE", f"{lr_mse:,.0f}")
        st.metric("线性回归 - R²", f"{lr_r2:.2f}")
    with col2:
        st.metric("随机森林 - MSE", f"{rf_mse:,.0f}")
        st.metric("随机森林 - R²", f"{rf_r2:.2f}")
    
    # 预测界面
    st.subheader("预测房价")
    st.markdown("请输入房屋信息，我们将为您预测房价")
    
    # 输入表单
    with st.form(key='prediction_form'):
        col1, col2 = st.columns(2)
        
        with col1:
            city = st.selectbox('城市', df['城市'].unique())
            region = st.selectbox('区域', df['区域'].unique())
            area = st.slider('面积(㎡)', 30, 200, 100)
            room_type = st.selectbox('户型', df['户型'].unique())
            orientation = st.selectbox('朝向', df['朝向'].unique())
            
        with col2:
            floor = st.slider('楼层', 1, 30, 15)
            year_built = st.slider('建筑年代', 1980, 2023, 2010)
            distance = st.slider('距离市中心距离(km)', 0, 30, 10)
            facilities = st.slider('周边设施数量', 0, 10, 5)
            price_index = st.slider('当地房价指数', 80, 120, 100)
        
        # 提交按钮
        submit_button = st.form_submit_button(label='预测房价')
    
    # 处理预测请求
    if submit_button:
        # 准备输入数据
        input_data = pd.DataFrame({
            '城市': [city],
            '区域': [region],
            '面积': [area],
            '户型': [room_type],
            '朝向': [orientation],
            '楼层': [floor],
            '建筑年代': [year_built],
            '距离市中心距离': [distance],
            '周边设施数量': [facilities],
            '当地房价指数': [price_index],
            '贷款利率': [4.5],  # 默认值
            'GDP增长率': [5.0]   # 默认值
        })
        
        # 特征工程
        input_encoded = pd.get_dummies(input_data, columns=['城市', '区域', '户型', '朝向'])
        
        # 确保输入特征与模型训练时一致
        missing_cols = set(X.columns) - set(input_encoded.columns)
        for col in missing_cols:
            input_encoded[col] = 0
        input_encoded = input_encoded[X.columns]
        
        # 预测
        lr_prediction = lr_model.predict(input_encoded)[0]
        rf_prediction = rf_model.predict(input_encoded)[0]
        
        # 显示预测结果
        st.success("预测完成！")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("线性回归预测房价(元/㎡)", f"{lr_prediction:,.0f}")
        with col2:
            st.metric("随机森林预测房价(元/㎡)", f"{rf_prediction:,.0f}")
        
        # 显示置信区间
        st.info(f"预计房价范围: {min(lr_prediction, rf_prediction) * 0.9:,.0f} - {max(lr_prediction, rf_prediction) * 1.1:,.0f} 元/㎡")

# 页脚
st.markdown("---")
st.markdown("© 2024 房价预测工具 - 使用模拟数据")

# 显示数据说明
with st.expander("📖 数据说明"):
    st.markdown("""
    ## 数据说明
    
    本工具使用的是模拟生成的房价数据，包含以下特征：
    
    ### 房产基本信息
    - **面积**: 房屋建筑面积(㎡)
    - **户型**: 房屋户型结构
    - **朝向**: 房屋朝向
    - **楼层**: 所在楼层
    - **建筑年代**: 房屋建造年份
    
    ### 地理位置特征
    - **城市**: 房屋所在城市
    - **区域**: 房屋所在区域
    - **距离市中心距离**: 距离市中心的直线距离(km)
    - **周边设施数量**: 周边配套设施数量
    
    ### 市场环境因素
    - **当地房价指数**: 当地房价指数
    - **贷款利率**: 当前贷款利率
    - **GDP增长率**: 当地GDP增长率
    
    ### 目标变量
    - **房价**: 房屋单价(元/㎡)
    
    数据生成遵循房地产市场的实际分布规律，具有合理的数值范围和相关性，能够支持房价预测模型的训练、测试与验证。
    """)

# 显示模型说明
with st.expander("🤖 模型说明"):
    st.markdown("""
    ## 模型说明
    
    本工具使用了两种机器学习模型进行房价预测：
    
    ### 线性回归模型
    - 简单易懂的统计模型
    - 可以解释特征与房价之间的线性关系
    - 计算速度快
    
    ### 随机森林模型
    - 强大的非线性模型
    - 可以捕捉特征之间的复杂交互关系
    - 对异常值鲁棒性好
    
    两种模型各有优缺点，建议结合使用以获得更准确的预测结果。
    """)
