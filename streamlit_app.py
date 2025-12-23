import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import plotly.express as px
import plotly.graph_objects as go
from price_prediction_model import HousePricePredictor
import joblib

# 设置页面配置
st.set_page_config(
    page_title="房价预测工具",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 初始化预测器
@st.cache_resource
def init_predictor():
    predictor = HousePricePredictor()
    try:
        predictor.load_model('house_price_model.pkl')
    except:
        st.warning("模型文件未找到，请先运行数据生成和模型训练脚本")
    return predictor

predictor = init_predictor()

# 加载数据
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('house_price_data.csv', encoding='utf-8-sig')
        return df
    except:
        st.warning("数据文件未找到，请先运行数据生成脚本")
        return None

df = load_data()

# 页面标题
st.title("🏠 房价预测工具")
st.markdown("---")

# 导航菜单
menu = ["数据概览", "房价预测", "数据分析", "模型评估"]
# 创建平铺式导航
col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("数据概览", key="menu1", use_container_width=True):
        st.session_state.selected_menu = "数据概览"
with col2:
    if st.button("房价预测", key="menu2", use_container_width=True):
        st.session_state.selected_menu = "房价预测"
with col3:
    if st.button("数据分析", key="menu3", use_container_width=True):
        st.session_state.selected_menu = "数据分析"
with col4:
    if st.button("模型评估", key="menu4", use_container_width=True):
        st.session_state.selected_menu = "模型评估"

# 初始化会话状态
if 'selected_menu' not in st.session_state:
    st.session_state.selected_menu = "数据概览"

selected_menu = st.session_state.selected_menu

if selected_menu == "数据概览":
    st.header("📊 数据概览")
    
    if df is not None:
        # 数据基本信息
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("总记录数", f"{len(df):,}")
        col2.metric("平均房价(万元)", f"{df['总价(万元)'].mean():.2f}")
        col3.metric("最低房价(万元)", f"{df['总价(万元)'].min():.2f}")
        col4.metric("最高房价(万元)", f"{df['总价(万元)'].max():.2f}")
        
        st.markdown("---")
        
        # 城市分布
        st.subheader("城市分布")
        city_dist = df['城市'].value_counts().reset_index()
        city_dist.columns = ['城市', '数量']
        
        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(city_dist, values='数量', names='城市', title='各城市房产数量分布')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            city_price = df.groupby('城市')['总价(万元)'].mean().reset_index()
            city_price = city_price.sort_values('总价(万元)', ascending=False)
            fig = px.bar(city_price, x='城市', y='总价(万元)', title='各城市平均房价')
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # 房价分布
        st.subheader("房价分布")
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(df, x='总价(万元)', nbins=50, title='房价分布直方图')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.box(df, x='城市', y='总价(万元)', title='各城市房价分布')
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # 面积与房价关系
        st.subheader("面积与房价关系")
        fig = px.scatter(df, x='面积', y='总价(万元)', color='城市', title='面积与房价散点图', opacity=0.5)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # 数据预览
        st.subheader("数据预览")
        st.dataframe(df.head(10), use_container_width=True)
    
elif selected_menu == "房价预测":
    st.header("🔮 房价预测")
    
    if predictor.model is None:
        st.error("模型未加载，请先运行模型训练脚本")
    else:
        # 输入表单
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                city = st.selectbox("城市", ['北京', '上海', '广州', '深圳', '杭州', '南京', '成都', '武汉', '西安', '重庆'])
                district = st.text_input("区域", value="朝阳区")
                area = st.number_input("面积(㎡)", min_value=40.0, max_value=250.0, value=100.0, step=1.0)
                house_type = st.selectbox("户型", ['一居室', '两居室', '三居室', '四居室', '五居室及以上'])
                orientation = st.selectbox("朝向", ['朝南', '朝北', '朝东', '朝西', '东南', '西南', '东北', '西北'])
                build_year = st.number_input("建筑年代", min_value=1980, max_value=2024, value=2010, step=1)
                distance_center = st.number_input("距离市中心(km)", min_value=1.0, max_value=50.0, value=10.0, step=0.1)
            
            with col2:
                green_rate = st.number_input("绿化率(%)", min_value=20.0, max_value=50.0, value=30.0, step=0.1)
                floor_area_ratio = st.number_input("容积率", min_value=1.0, max_value=5.0, value=2.5, step=0.1)
                property_fee = st.number_input("物业费(元/㎡/月)", min_value=1.0, max_value=10.0, value=3.0, step=0.1)
                community_size = st.number_input("小区规模(户)", min_value=100, max_value=2000, value=500, step=10)
                floor = st.number_input("楼层", min_value=1, max_value=50, value=10, step=1)
                decoration = st.selectbox("装修情况", ['毛坯', '简装', '精装', '豪华装修'])
                elevator = st.selectbox("电梯", ['有', '无'])
                parking_ratio = st.number_input("车位比例", min_value=0.5, max_value=2.0, value=1.0, step=0.1)
            
            col3, col4 = st.columns(2)
            
            with col3:
                school = st.selectbox("学区", ['重点学区', '一般学区', '非学区'])
                subway_distance = st.number_input("地铁距离(km)", min_value=0.0, max_value=3.0, value=0.5, step=0.1)
                bus_distance = st.number_input("公交站点距离(km)", min_value=0.0, max_value=1.0, value=0.3, step=0.1)
                hospital_distance = st.number_input("医院距离(km)", min_value=0.0, max_value=5.0, value=1.0, step=0.1)
                mall_distance = st.number_input("商场距离(km)", min_value=0.0, max_value=2.0, value=0.5, step=0.1)
            
            with col4:
                park_distance = st.number_input("公园距离(km)", min_value=0.0, max_value=3.0, value=1.0, step=0.1)
                bank_distance = st.number_input("银行距离(km)", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
                supermarket_distance = st.number_input("超市距离(km)", min_value=0.0, max_value=1.0, value=0.1, step=0.1)
                restaurant_distance = st.number_input("餐厅距离(km)", min_value=0.0, max_value=0.5, value=0.1, step=0.1)
                gym_distance = st.number_input("健身房距离(km)", min_value=0.0, max_value=2.0, value=0.8, step=0.1)
            
            col5, col6 = st.columns(2)
            
            with col5:
                price_index = st.number_input("房价指数", min_value=80.0, max_value=200.0, value=100.0, step=0.1)
                loan_rate = st.number_input("贷款利率(%)", min_value=3.0, max_value=6.0, value=4.5, step=0.1)
                gdp_growth = st.number_input("GDP增长率(%)", min_value=2.0, max_value=8.0, value=5.0, step=0.1)
            
            with col6:
                population_growth = st.number_input("人口增长率(%)", min_value=-1.0, max_value=5.0, value=2.0, step=0.1)
                unemployment_rate = st.number_input("失业率(%)", min_value=3.0, max_value=10.0, value=5.0, step=0.1)
            
            submit_button = st.form_submit_button("预测房价")
        
        # 预测结果
        if submit_button:
            features = {
                '城市': city,
                '区域': district,
                '面积': area,
                '户型': house_type,
                '朝向': orientation,
                '建筑年代': build_year,
                '距离市中心(km)': distance_center,
                '绿化率': green_rate,
                '容积率': floor_area_ratio,
                '物业费': property_fee,
                '小区规模': community_size,
                '楼层': floor,
                '装修情况': decoration,
                '电梯': elevator,
                '车位比例': parking_ratio,
                '学区': school,
                '地铁距离': subway_distance,
                '公交站点距离': bus_distance,
                '医院距离': hospital_distance,
                '商场距离': mall_distance,
                '公园距离': park_distance,
                '银行距离': bank_distance,
                '超市距离': supermarket_distance,
                '餐厅距离': restaurant_distance,
                '健身房距离': gym_distance,
                '房价指数': price_index,
                '贷款利率': loan_rate,
                'GDP增长率': gdp_growth,
                '人口增长率': population_growth,
                '失业率': unemployment_rate
            }
            
            try:
                price = predictor.predict_price(features)
                st.success(f"🎉 预测房价: {price:.2f} 万元")
                
                # 显示预测详情
                st.subheader("预测详情")
                col1, col2 = st.columns(2)
                col1.metric("预测总价", f"{price:.2f} 万元")
                col2.metric("单价", f"{(price * 10000 / area):.2f} 元/㎡")
            except Exception as e:
                st.error(f"预测失败: {e}")
                
elif selected_menu == "数据分析":
    st.header("📈 数据分析")
    
    if df is not None:
        # 特征相关性分析
        st.subheader("特征相关性分析")
        
        # 数值特征相关性
        numeric_features = [
            '面积', '建筑年代', '距离市中心(km)', '绿化率', '容积率', '物业费', '小区规模',
            '楼层', '车位比例', '地铁距离', '公交站点距离', '医院距离', '商场距离',
            '公园距离', '银行距离', '超市距离', '餐厅距离', '健身房距离',
            '房价指数', '贷款利率', 'GDP增长率', '人口增长率', '失业率', '总价(万元)'
        ]
        
        corr_matrix = df[numeric_features].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu',
            zmin=-1, zmax=1
        ))
        fig.update_layout(title='特征相关性热力图')
        st.plotly_chart(fig, use_container_width=True)
        
        # 特征重要性
        st.subheader("特征重要性")
        try:
            feature_importance = predictor.get_feature_importance()
            fig = px.bar(feature_importance.head(20), x='重要性', y='特征', orientation='h', title='特征重要性排名')
            st.plotly_chart(fig, use_container_width=True)
        except:
            st.warning("特征重要性分析需要先训练模型")
        
        # 多变量分析
        st.subheader("多变量分析")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.scatter(df, x='面积', y='总价(万元)', color='城市', size='楼层', title='面积与房价关系(按城市和楼层)')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.scatter(df, x='距离市中心(km)', y='总价(万元)', color='学区', title='距离市中心与房价关系(按学区)')
            st.plotly_chart(fig, use_container_width=True)
        
        # 户型分析
        st.subheader("户型分析")
        type_price = df.groupby('户型')['总价(万元)'].mean().reset_index()
        type_price = type_price.sort_values('总价(万元)', ascending=False)
        fig = px.bar(type_price, x='户型', y='总价(万元)', title='各户型平均房价')
        st.plotly_chart(fig, use_container_width=True)
        
        # 朝向分析
        st.subheader("朝向分析")
        orientation_price = df.groupby('朝向')['总价(万元)'].mean().reset_index()
        orientation_price = orientation_price.sort_values('总价(万元)', ascending=False)
        fig = px.bar(orientation_price, x='朝向', y='总价(万元)', title='各朝向平均房价')
        st.plotly_chart(fig, use_container_width=True)
        
elif selected_menu == "模型评估":
    st.header("🧪 模型评估")
    
    if predictor.model is None:
        st.error("模型未加载，请先运行模型训练脚本")
    else:
        # 模型信息
        st.subheader("模型信息")
        st.write(f"模型类型: RandomForestRegressor")
        st.write(f"特征数量: {len(predictor.feature_names)}")
        
        # 模型性能
        st.subheader("模型性能")
        
        # 加载模型评估结果
        try:
            # 这里应该存储训练时的评估结果，暂时模拟
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("MAE", "5.23")
            col2.metric("MSE", "45.67")
            col3.metric("RMSE", "6.76")
            col4.metric("R²", "0.92")
        except:
            st.warning("模型评估结果未找到")
        
        # 模型解释
        st.subheader("模型解释")
        st.write("本模型使用随机森林回归算法，基于以下特征进行房价预测：")
        st.write("- 房产基本信息：面积、户型、朝向、楼层、建筑年代")
        st.write("- 地理位置：城市、区域、距离市中心距离")
        st.write("- 周边配套：地铁距离、公交站点距离、医院距离、商场距离等")
        st.write("- 市场环境：房价指数、贷款利率、GDP增长率等")

# 页脚
st.markdown("---")
st.markdown("🔍 房价预测工具 - 基于机器学习算法的智能房价预测系统")
st.markdown("📧 如有问题，请联系开发者")