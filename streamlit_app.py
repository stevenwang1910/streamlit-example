import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import datetime
import json
import base64

# 配置页面
st.set_page_config(
    page_title="气象数据可视化看板",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 全局配置
CONFIG = {
    "app_title": "气象数据可视化看板",
    "app_description": "面向气象分析师与科普人员的轻量级数据可视化系统",
    "supported_data_types": ["气温", "降水", "碳排放"],
    "supported_regions": ["全球", "亚洲", "欧洲", "非洲", "北美洲", "南美洲", "大洋洲"],
    "supported_years": list(range(1950, 2025)),
    "default_year": 2020,
    "theme": "light",
    "debug": False
}

# 初始化会话状态
if 'user_role' not in st.session_state:
    st.session_state.user_role = 'guest'
if 'selected_data_type' not in st.session_state:
    st.session_state.selected_data_type = '气温'
if 'selected_region' not in st.session_state:
    st.session_state.selected_region = '全球'
if 'selected_year' not in st.session_state:
    st.session_state.selected_year = CONFIG['default_year']
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'mock_data' not in st.session_state:
    st.session_state.mock_data = None

# 数据导入模块
@st.cache_data
def load_mock_data():
    """生成模拟气象数据"""
    np.random.seed(42)
    years = CONFIG['supported_years']
    regions = CONFIG['supported_regions'][1:]
    data_types = CONFIG['supported_data_types']
    
    data = []
    for year in years:
        for region in regions:
            for data_type in data_types:
                if data_type == '气温':
                    value = np.random.normal(15 + (year - 1950) * 0.05, 5)
                elif data_type == '降水':
                    value = np.random.normal(800 + (year - 1950) * 2, 200)
                elif data_type == '碳排放':
                    value = np.random.normal(5 + (year - 1950) * 0.1, 2)
                
                data.append({
                    '年份': year,
                    '地区': region,
                    '数据类型': data_type,
                    '数值': round(value, 2),
                    '单位': '°C' if data_type == '气温' else 'mm' if data_type == '降水' else '亿吨'
                })
    
    df = pd.DataFrame(data)
    return df

def import_data():
    """数据导入界面"""
    st.sidebar.header("数据导入")
    
    # 数据来源选择
    data_source = st.sidebar.radio(
        "选择数据来源",
        ["使用模拟数据", "上传CSV文件", "上传Excel文件"]
    )
    
    if data_source == "使用模拟数据":
        if st.sidebar.button("加载模拟数据"):
            with st.spinner("加载模拟数据..."):
                st.session_state.mock_data = load_mock_data()
                st.session_state.data_loaded = True
                st.session_state.data_source = "模拟数据"
            st.success("模拟数据加载完成!")
    
    elif data_source == "上传CSV文件":
        uploaded_file = st.sidebar.file_uploader("选择CSV文件", type="csv")
        if uploaded_file is not None:
            with st.spinner("导入CSV数据..."):
                try:
                    df = pd.read_csv(uploaded_file)
                    # 验证数据格式
                    required_columns = ['年份', '地区', '数据类型', '数值', '单位']
                    if all(col in df.columns for col in required_columns):
                        # 确保年份数据类型为整数
                        df['年份'] = df['年份'].astype(int)
                        st.session_state.mock_data = df
                        st.session_state.data_loaded = True
                        st.session_state.data_source = "CSV文件"
                        st.success("CSV数据导入成功!")
                    else:
                        st.error("CSV文件格式不正确，请确保包含以下列：年份、地区、数据类型、数值、单位")
                except Exception as e:
                    st.error(f"导入失败：{str(e)}")
    
    elif data_source == "上传Excel文件":
        uploaded_file = st.sidebar.file_uploader("选择Excel文件", type="xlsx")
        if uploaded_file is not None:
            with st.spinner("导入Excel数据..."):
                try:
                    df = pd.read_excel(uploaded_file)
                    # 验证数据格式
                    required_columns = ['年份', '地区', '数据类型', '数值', '单位']
                    if all(col in df.columns for col in required_columns):
                        # 确保年份数据类型为整数
                        df['年份'] = df['年份'].astype(int)
                        st.session_state.mock_data = df
                        st.session_state.data_loaded = True
                        st.session_state.data_source = "Excel文件"
                        st.success("Excel数据导入成功!")
                    else:
                        st.error("Excel文件格式不正确，请确保包含以下列：年份、地区、数据类型、数值、单位")
                except Exception as e:
                    st.error(f"导入失败：{str(e)}")
    
    # 显示当前数据信息
    if st.session_state.data_loaded:
        st.sidebar.info(f"当前数据来源: {st.session_state.get('data_source', '未知')}")
        st.sidebar.info(f"数据行数: {len(st.session_state.mock_data)}")

# 多维度数据筛选器
def data_filter():
    """数据筛选组件"""
    st.sidebar.header("数据筛选")
    
    # 数据类型筛选
    selected_data_type = st.sidebar.selectbox(
        "选择数据类型",
        CONFIG['supported_data_types'],
        index=CONFIG['supported_data_types'].index(st.session_state.selected_data_type)
    )
    
    # 地区筛选
    selected_region = st.sidebar.selectbox(
        "选择地区",
        CONFIG['supported_regions'],
        index=CONFIG['supported_regions'].index(st.session_state.selected_region)
    )
    
    # 年份筛选
    selected_year = st.sidebar.slider(
        "选择年份",
        min_value=CONFIG['supported_years'][0],
        max_value=CONFIG['supported_years'][-1],
        value=st.session_state.selected_year,
        step=1
    )
    
    # 更新会话状态
    st.session_state.selected_data_type = selected_data_type
    st.session_state.selected_region = selected_region
    st.session_state.selected_year = selected_year
    
    return selected_data_type, selected_region, selected_year

# 交互式可视化图表组件
def visualize_data(df, data_type, region, year):
    """可视化数据"""
    st.header(f"{data_type} 数据可视化")
    
    # 过滤数据
    if region == '全球':
        filtered_df = df[df['数据类型'] == data_type]
    else:
        filtered_df = df[(df['数据类型'] == data_type) & (df['地区'] == region)]
    
    # 年份趋势图
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"{region} {data_type} 年度趋势")
        trend_data = filtered_df.groupby('年份')['数值'].mean().reset_index()
        
        trend_chart = alt.Chart(trend_data).mark_line(point=True).encode(
            x=alt.X('年份:Q', axis=alt.Axis(format='d')),
            y='数值:Q',
            tooltip=[alt.Tooltip('年份:Q', format='d'), '数值:Q']
        ).properties(
            width=600,
            height=400
        ).interactive()
        st.altair_chart(trend_chart, width='stretch')
    
    with col2:
        st.subheader(f"{year} 年各地区 {data_type} 对比")
        year_data = df[(df['数据类型'] == data_type) & (df['年份'] == year)]
        
        bar_chart = alt.Chart(year_data).mark_bar().encode(
            x='地区:N',
            y='数值:Q',
            color='地区:N',
            tooltip=['地区:N', '数值:Q']
        ).properties(
            width=600,
            height=400
        ).interactive()
        st.altair_chart(bar_chart, width='stretch')
    
    # 详细数据表格
    st.subheader(f"详细数据 ({data_type}, {region}, {year})")
    detailed_data = filtered_df[filtered_df['年份'] == year]
    st.dataframe(detailed_data, width='stretch')

# 数据导出功能
def export_data(df, data_type, region, year):
    """导出数据"""
    st.sidebar.header("数据导出")
    
    # 导出当前筛选数据
    filtered_df = df[(df['数据类型'] == data_type) & (df['年份'] == year)]
    if region != '全球':
        filtered_df = filtered_df[filtered_df['地区'] == region]
    
    # 导出为CSV
    csv = filtered_df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{data_type}_{region}_{year}.csv">下载CSV文件</a>'
    st.sidebar.markdown(href, unsafe_allow_html=True)
    
    # 导出为JSON
    json_data = filtered_df.to_json(orient='records')
    b64_json = base64.b64encode(json_data.encode()).decode()
    href_json = f'<a href="data:file/json;base64,{b64_json}" download="{data_type}_{region}_{year}.json">下载JSON文件</a>'
    st.sidebar.markdown(href_json, unsafe_allow_html=True)

# 用户权限管理模块
def user_authentication():
    """用户认证与权限管理"""
    st.sidebar.header("用户管理")
    
    # 登录/注册界面
    if st.session_state.user_role == 'guest':
        username = st.sidebar.text_input("用户名")
        password = st.sidebar.text_input("密码", type="password")
        
        col_login, col_register = st.sidebar.columns(2)
        
        with col_login:
            if st.button("登录"):
                # 简化的认证逻辑
                if username and password:
                    if username == 'admin' and password == 'admin':
                        st.session_state.user_role = 'admin'
                        st.success("管理员登录成功")
                    elif username == 'user' and password == 'user':
                        st.session_state.user_role = 'user'
                        st.success("普通用户登录成功")
                    else:
                        st.error("用户名或密码错误")
                else:
                    st.warning("请输入用户名和密码")
        
        with col_register:
            if st.button("注册"):
                # 简化的注册逻辑
                if username and password:
                    st.success("注册成功，请登录")
                else:
                    st.warning("请输入用户名和密码")
    else:
        st.sidebar.info(f"当前用户: {st.session_state.user_role}")
        if st.sidebar.button("退出登录"):
            st.session_state.user_role = 'guest'
            st.success("已退出登录")

# 主程序
def main():
    st.title(CONFIG['app_title'])
    st.markdown(CONFIG['app_description'])
    
    # 用户认证
    user_authentication()
    
    # 数据导入
    import_data()
    
    # 数据筛选
    data_type, region, year = data_filter()
    
    # 可视化
    if st.session_state.data_loaded:
        visualize_data(st.session_state.mock_data, data_type, region, year)
        
        # 数据导出
        export_data(st.session_state.mock_data, data_type, region, year)
    else:
        st.warning("请先导入数据")

if __name__ == "__main__":
    main()
