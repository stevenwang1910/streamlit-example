import streamlit as st
import pandas as pd
import numpy as np
from textblob import TextBlob
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# 下载必要的NLTK数据
nltk.download('punkt')
nltk.download('stopwords')

# 设置页面配置
st.set_page_config(
    page_title="情感分析工具",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义样式
st.markdown("""
<style>
    .main {background-color: #f5f5f5;}
    .stButton>button {background-color: #4CAF50; color: white; border-radius: 5px;}
    .stTextArea>div>div>textarea {font-family: 'Microsoft YaHei'; font-size: 14px;}
    .result-card {background-color: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); margin-bottom: 20px;}
    .emotion-label {font-weight: bold; font-size: 18px;}
    .emotion-positive {color: #4CAF50;}
    .emotion-negative {color: #f44336;}
    .emotion-neutral {color: #FF9800;}
</style>
""", unsafe_allow_html=True)

# 标题
st.title("💬 情感分析工具")
st.markdown("---")

# 输入区域
st.subheader("输入文本")
text_input = st.text_area("请输入需要分析的文本（用户评论、客服对话等）", height=150)

# 分析按钮
if st.button("开始分析"):
    if text_input.strip() == "":
        st.warning("请输入需要分析的文本！")
    else:
        # 处理带引号的文本
        cleaned_text = text_input.replace('"', '').replace("'", "")
        # 情感分析
        blob = TextBlob(cleaned_text)
        sentiment_score = blob.sentiment.polarity
        subjectivity_score = blob.sentiment.subjectivity

        # 调试信息
        st.write(f"清理后的文本: {cleaned_text}")
        st.write(f"情感得分: {sentiment_score}")
        st.write(f"主观性得分: {subjectivity_score}")

        # 情感分类
        if sentiment_score > 0.1:
            sentiment_label = "正面"
            sentiment_color = "emotion-positive"
        elif sentiment_score < -0.1:
            sentiment_label = "负面"
            sentiment_color = "emotion-negative"
        else:
            sentiment_label = "中性"
            sentiment_color = "emotion-neutral"

        # 情感强度
        emotion_intensity = abs(sentiment_score)
        if emotion_intensity < 0.3:
            intensity_label = "弱"
        elif emotion_intensity < 0.7:
            intensity_label = "中"
        else:
            intensity_label = "强"

        # 关键信息提取
        # 优化中文处理
        stop_words = set(stopwords.words('english'))
        # 添加中文停用词
        chinese_stopwords = ["的", "了", "和", "是", "在", "我", "有", "也", "就", "都", "要", "很", "可以", "一个", "这个", "那个", "我们", "你们", "他们", "自己", "什么", "怎么", "哪里", "时候", "今天", "明天", "后天", "昨天", "前天", "现在", "过去", "未来", "然后", "但是", "而且", "所以", "因为", "虽然", "即使", "如果", "那么", "这样", "那样", "这个", "那个", "这些", "那些", "这里", "那里", "这边", "那边", "以上", "以下", "之外", "之内", "之间", "之后", "之前", "开始", "结束", "进行", "完成", "实现", "达到", "取得", "获得", "得到", "失去", "丢失", "忘记", "记得", "想起", "知道", "了解", "明白", "清楚", "理解", "认识", "熟悉", "陌生", "喜欢", "讨厌", "爱", "恨", "高兴", "快乐", "悲伤", "难过", "生气", "愤怒", "惊讶", "惊奇", "害怕", "恐惧", "担心", "担忧", "希望", "期望", "想要", "需要", "应该", "必须", "可以", "可能", "也许", "大概", "大约", "几乎", "差不多", "完全", "全部", "所有", "一些", "一点", "很多", "非常", "很", "太", "更", "最", "好", "坏", "大", "小", "高", "低", "长", "短", "宽", "窄", "厚", "薄", "重", "轻", "快", "慢", "远", "近", "深", "浅", "上", "下", "左", "右", "前", "后", "里", "外", "内", "外", "中", "间", "东", "南", "西", "北", "里", "外", "内", "外", "中", "间", "多", "少", "好", "坏", "是", "否", "对", "错", "真", "假", "有", "无", "在", "不在", "来", "去", "进", "出", "上", "下", "左", "右", "前", "后", "里", "外", "内", "外", "中", "间", "打开", "关闭", "开始", "结束", "进行", "完成", "实现", "达到", "取得", "获得", "得到", "失去", "丢失", "忘记", "记得", "想起", "知道", "了解", "明白", "清楚", "理解", "认识", "熟悉", "陌生", "喜欢", "讨厌", "爱", "恨", "高兴", "快乐", "悲伤", "难过", "生气", "愤怒", "惊讶", "惊奇", "害怕", "恐惧", "担心", "担忧", "希望", "期望", "想要", "需要", "应该", "必须", "可以", "可能", "也许", "大概", "大约", "几乎", "差不多", "完全", "全部", "所有", "一些", "一点", "很多", "非常", "很", "太", "更", "最"]
        stop_words.update(chinese_stopwords)
        
        tokens = word_tokenize(cleaned_text)
        filtered_tokens = [token.lower() for token in tokens if token.isalnum() and token.lower() not in stop_words]
        word_counts = Counter(filtered_tokens)
        top_keywords = word_counts.most_common(10)
        
        # 调试信息
        st.write(f"分词结果: {tokens}")
        st.write(f"过滤后词汇: {filtered_tokens}")
        st.write(f"关键词统计: {word_counts}")

        # 显示分析结果
        st.markdown("---")
        st.subheader("分析结果")

        # 情感倾向
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown(f'<h3>情感倾向</h3>', unsafe_allow_html=True)
            st.markdown(f'<p class="emotion-label {sentiment_color}">{sentiment_label}</p>', unsafe_allow_html=True)
            st.markdown(f'<p>情感得分: {sentiment_score:.2f}</p>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # 情感强度
        with col2:
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown(f'<h3>情感强度</h3>', unsafe_allow_html=True)
            st.markdown(f'<p class="emotion-label">{intensity_label}</p>', unsafe_allow_html=True)
            st.markdown(f'<p>强度值: {emotion_intensity:.2f}</p>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # 关键信息
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown(f'<h3>关键信息</h3>', unsafe_allow_html=True)
        if top_keywords:
            keywords_df = pd.DataFrame(top_keywords, columns=['关键词', '出现次数'])
            st.dataframe(keywords_df, use_container_width=True)

            # 词云
            st.markdown(f'<h4>词云展示</h4>', unsafe_allow_html=True)
            wordcloud = WordCloud(
                width=800, 
                height=400, 
                background_color='white'
            ).generate_from_frequencies(word_counts)

            plt.figure(figsize=(12, 6))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            st.pyplot(plt)
        else:
            st.markdown(f'<p>未检测到有效关键词</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # 原始文本
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown(f'<h3>原始文本</h3>', unsafe_allow_html=True)
        st.markdown(f'<p>{text_input}</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# 使用说明
st.sidebar.header("使用说明")
st.sidebar.markdown("""
1. 在输入框中粘贴或输入需要分析的文本
2. 点击"开始分析"按钮
3. 查看以下分析结果：
   - 情感倾向（正面/负面/中性）
   - 情感强度（弱/中/强）
   - 关键信息（关键词统计和词云）
   - 原始文本

**适用场景：**
- 用户评论分析
- 客服对话记录
- 社交媒体内容
- 产品反馈
""")

# 关于
st.sidebar.header("关于工具")
st.sidebar.markdown("""
这是一个面向产品运营与客服人员的轻量级情感分析工具，无需编程知识即可使用。

**功能特点：**
- 实时情感分类
- 量化情感强度
- 自动提取关键信息
- 直观的可视化展示
- 支持中英文文本
""")
