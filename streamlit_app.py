import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import os

# 设置页面配置
st.set_page_config(page_title="气象数据可视化看板", layout="wide")

# 页面标题
st.title("🌍 气象数据可视化看板")
st.subheader("全球气温、降水与碳排放数据分析系统")

# 数据导入模块
st.sidebar.header("📊 数据导入")

# 加载模拟数据
@st.cache_data
def load_weather_data():
    try:
        df = pd.read_csv('weather_data.csv', encoding='utf-8-sig')
        df['日期'] = pd.to_datetime(df['日期'])
        # 将日期列转换为字符串类型以避免Timestamp转换错误
        df['日期'] = df['日期'].dt.strftime('%Y-%m-%d')
        return df
    except Exception as e:
        st.error(f"数据加载失败: {e}")
        return None

# 加载数据
weather_data = load_weather_data()

if weather_data is not None:
    # 数据预览
    with st.expander("📋 数据预览"):
        st.dataframe(weather_data.head(10), width='stretch')
    
    # 数据统计信息
    with st.expander("📈 数据统计"):
        st.write("数据统计信息:")
        st.dataframe(weather_data.describe(), width='stretch')
    
    # 多维度数据筛选器
    st.sidebar.header("🔍 数据筛选")
    
    # 时间范围筛选
    # 将日期字符串转换为datetime类型以进行正确的比较
    weather_data['日期'] = pd.to_datetime(weather_data['日期'])
    min_date = weather_data['日期'].min()
    max_date = weather_data['日期'].max()
    
    start_date, end_date = st.sidebar.date_input(
        "时间范围",
        value=[min_date, max_date],
        min_value=min_date,
        max_value=max_date
    )
    # 将date类型转换为datetime64[ns]类型以进行正确的比较
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    
    # 地区筛选
    regions = weather_data['地区'].unique()
    selected_regions = st.sidebar.multiselect("选择地区", regions, default=regions)
    
    # 国家筛选
    countries = weather_data[weather_data['地区'].isin(selected_regions)]['国家'].unique()
    selected_countries = st.sidebar.multiselect("选择国家", countries, default=countries)
    
    # 数据指标筛选
    metrics = ['气温(℃)', '降水(mm)', '碳排放(万吨)', '气温异常(℃)']
    selected_metrics = st.sidebar.multiselect("选择指标", metrics, default=metrics)
    
    # 应用筛选
    filtered_data = weather_data[
        (weather_data['日期'] >= start_date) &
        (weather_data['日期'] <= end_date) &
        (weather_data['地区'].isin(selected_regions)) &
        (weather_data['国家'].isin(selected_countries))
    ]
    
    # 交互式可视化图表组件
    st.header("📊 交互式可视化分析")
    
    # 时间序列分析
    st.subheader("📈 时间序列分析")
    
    # 选择要分析的指标
    analysis_metric = st.selectbox("选择分析指标", metrics)
    
    # 按地区分组
    grouped_by_region = filtered_data.groupby(['日期', '地区'])[analysis_metric].mean().reset_index()
    
    # 时间序列图表
    fig_time_series = px.line(grouped_by_region, x='日期', y=analysis_metric, color='地区',
                            title=f'{analysis_metric} 时间序列分析（按地区）')
    fig_time_series.update_layout(showlegend=True)
    st.plotly_chart(fig_time_series, width='stretch')
    
    # 热力图分析
    st.subheader("🔥 热力图分析")
    
    # 计算年度平均值
    yearly_data = filtered_data.groupby(['年份', '国家'])[analysis_metric].mean().reset_index()
    
    # 热力图
    fig_heatmap = px.density_heatmap(yearly_data, x='年份', y='国家', z=analysis_metric,
                                    title=f'{analysis_metric} 年度热力图（按国家）')
    st.plotly_chart(fig_heatmap, width='stretch')
    
    # 散点图分析
    st.subheader("🔗 相关性分析")
    
    # 选择两个指标进行相关性分析
    metric1, metric2 = st.selectbox("选择第一个指标", metrics), st.selectbox("选择第二个指标", metrics)
    
    if metric1 != metric2:
        fig_scatter = px.scatter(filtered_data, x=metric1, y=metric2, color='地区',
                                title=f'{metric1} 与 {metric2} 相关性分析')
        st.plotly_chart(fig_scatter, width='stretch')
    
    # 数据导出功能
    st.sidebar.header("💾 数据导出")
    
    if st.sidebar.button("导出筛选后的数据"):
        # 将筛选后的数据转换为CSV
        csv = filtered_data.to_csv(index=False, encoding='utf-8-sig')
        
        # 提供下载链接
        st.sidebar.download_button(
            label="下载CSV文件",
            data=csv,
            file_name=f'weather_data_{datetime.now().strftime("%Y%m%d%H%M%S")}.csv',
            mime='text/csv'
        )
        st.sidebar.success("数据已准备好，点击下载按钮保存")
    
    # 用户权限管理模块
    st.sidebar.header("👤 用户权限")
    
    # 模拟用户登录（简单版本）
    if 'user_role' not in st.session_state:
        st.session_state.user_role = "普通用户"
    
    # 用户登录表单
    with st.sidebar.expander("用户登录"):
        username = st.text_input("用户名")
        password = st.text_input("密码", type="password")
        if st.button("登录"):
            # 模拟用户验证
            if username == "admin" and password == "admin123":
                st.session_state.user_role = "管理员"
                st.sidebar.success("登录成功！欢迎管理员")
            elif username == "analyst" and password == "analyst123":
                st.session_state.user_role = "分析师"
                st.sidebar.success("登录成功！欢迎分析师")
            elif username == "user" and password == "user123":
                st.session_state.user_role = "普通用户"
                st.sidebar.success("登录成功！欢迎普通用户")
            else:
                st.sidebar.error("用户名或密码错误")
    
    # 显示当前用户角色
    st.sidebar.write(f"当前角色：{st.session_state.user_role}")
    
    # 权限控制
    if st.session_state.user_role == "管理员":
        st.sidebar.success("管理员权限：可查看所有数据和功能")
        st.sidebar.write("- 数据导入/导出")
        st.sidebar.write("- 数据筛选")
        st.sidebar.write("- 可视化分析")
        st.sidebar.write("- 用户管理")
        
        # 用户管理功能
        with st.sidebar.expander("用户管理"):
            st.write("用户列表：")
            st.write("- 管理员：admin")
            st.write("- 分析师：analyst")
            st.write("- 普通用户：user")
            st.write("（模拟用户管理功能）")
    elif st.session_state.user_role == "分析师":
        st.sidebar.success("分析师权限：可查看和分析数据")
        st.sidebar.write("- 数据筛选")
        st.sidebar.write("- 可视化分析")
        st.sidebar.write("- 数据导出")
    else:
        st.sidebar.success("普通用户权限：可查看数据和图表")
        st.sidebar.write("- 数据查看")
        st.sidebar.write("- 图表查看")
    
    # 权限控制示例：根据用户角色显示/隐藏功能
    if st.session_state.user_role == "普通用户":
        # 普通用户只能查看数据和图表，不能进行筛选和导出
        filtered_data = weather_data
        selected_metrics = metrics
        st.warning("普通用户只能查看完整数据，不能进行筛选和导出")
else:
    st.warning("请先确保weather_data.csv文件存在于当前目录")
